# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN cache layout shared by the scheduler, model and workers."""

# Compact pages store conv_state, ssm_state, keys, values, decay and pending.
GDN_COMPACT_STATE_COUNT = 6
