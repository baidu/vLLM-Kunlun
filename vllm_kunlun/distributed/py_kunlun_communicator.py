"""Kunlun XCCL communicator for Swift's asymmetric 4+1 weight sync group.

The weight-sync data path is torch.distributed.ProcessGroupXCCL, which is
provided by torch_xmlir and backed by BKCL.  The relay is split into an
inter-host group (rollout TP0 <-> trainer) and an intra-rollout group
(TP0..TP3), because BKCL requires equal rank counts on participating hosts.
"""

import datetime
import logging
import time

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


class PyKunlunCommunicator:
    """ProcessGroupXCCL relay for the server-mode GRPO 4+1 layout."""

    def __init__(self, group, device, library_path=None):
        del library_path  # Kept for drop-in compatibility with PyNcclCommunicator.
        self.group = group
        self.rank = group.rank
        self.world_size = group.world_size
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        if self.device.index is None:
            self.device = torch.device(self.device.type, torch.cuda.current_device())

        self.disabled = self.world_size == 1
        self.available = False
        self.backend = "xccl-kccl-relay"
        self._contexts = []
        self._phases = []
        self._context_by_ranks = {}
        self._bytes = 0
        self._elapsed = 0.0

        if self.disabled:
            self.available = True
            return

        # Swift's server mode creates tp * dp rollout ranks plus one trainer
        # rank.  The validated deployment is TP=4, DP=1: rollout ranks 0..3,
        # trainer rank 4.  Each BKCL host group therefore has a valid size.
        self._trainer = self.world_size - 1
        if self._trainer < 1:
            raise ValueError(f"Invalid Kunlun relay world size: {self.world_size}")

        with torch.cuda.device(self.device):
            try:
                inter = (0, self._trainer)
                self._add_phase(inter, root=1)

                if self._trainer > 1:
                    intra = tuple(range(self._trainer))
                    self._add_phase(intra, root=0)

                self.available = True
            except Exception:
                self.destroy()
                raise

        logger.info(
            "Kunlun weight sync backend=%s rank=%d/%d device=%s",
            self.backend,
            self.rank,
            self.world_size,
            self.device,
        )

    def _add_phase(self, ranks, root):
        """Create one isolated XCCL process group for a relay phase."""
        self._phases.append(ranks)
        if self.rank not in ranks:
            return

        subgroup_rank = ranks.index(self.rank)
        prefix = "swift-kunlun-xccl-" + "-".join(map(str, ranks)) + "-"
        store = dist.PrefixStore(prefix, self.group.store)
        pg = dist.ProcessGroupXCCL(
            store, subgroup_rank, len(ranks), datetime.timedelta(seconds=1800)
        )
        context = (pg, root)
        self._contexts.append(context)
        self._context_by_ranks[ranks] = context

    def _barrier(self):
        self.group.barrier(timeout=1800)

    def _validate_tensor(self, tensor, src):
        if (
            src != self._trainer
            or tensor.device != self.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"Invalid XCCL source {src}, device {tensor.device} or stride {tensor.stride()}"
            )

    def broadcast(self, tensor, src, stream=None):
        del stream  # ProcessGroupXCCL owns the current device stream.
        if self.disabled or not tensor.numel():
            return
        if not self.available:
            raise RuntimeError("Kunlun communicator is closed")
        self._validate_tensor(tensor, src)

        with torch.cuda.device(self.device):
            start = time.perf_counter()
            for ranks in self._phases:
                # Every rank enters the same control barriers.  Only members
                # of the current phase execute its XCCL collective.
                self._barrier()
                context = self._context_by_ranks.get(ranks)
                if context is not None:
                    pg, root = context
                    pg.broadcast(tensor, root).wait()
                    torch.cuda.current_stream().synchronize()
                self._barrier()
            self._elapsed += time.perf_counter() - start
            self._bytes += tensor.numel() * tensor.element_size()

    def all_reduce(self, tensor, op=None, stream=None):
        """Reduce across the relay group using the same phase ordering.

        This is primarily an API-compatible implementation.  The GRPO hot
        path uses broadcast; for the validated 4+1 deployment, all-reduce is
        executed over the inter-host phase and then the rollout intra-host
        phase, with the same ordered participation barriers.
        """
        del stream
        if self.disabled or not tensor.numel():
            return
        if not self.available:
            raise RuntimeError("Kunlun communicator is closed")

        with torch.cuda.device(self.device):
            for ranks in self._phases:
                self._barrier()
                context = self._context_by_ranks.get(ranks)
                if context is not None:
                    pg, _ = context
                    pg.allreduce(tensor, op or dist.ReduceOp.SUM).wait()
                    torch.cuda.current_stream().synchronize()
                self._barrier()

    def destroy(self):
        if not self._contexts:
            self.available = False
            return
        with torch.cuda.device(self.device):
            for pg, _ in reversed(self._contexts):
                shutdown = getattr(pg, "shutdown", None)
                if shutdown is not None:
                    try:
                        shutdown()
                    except Exception:
                        logger.debug("Ignoring XCCL shutdown error", exc_info=True)
        self._contexts = []
        self._context_by_ranks = {}
        self.available = False
        logger.info(
            "Kunlun sync backend=%s rank=%d bytes=%d broadcast_seconds=%.3f",
            self.backend,
            self.rank,
            self._bytes,
            self._elapsed,
        )

    def __del__(self):
        if getattr(self, "available", False):
            self.destroy()
