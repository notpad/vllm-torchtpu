# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections.abc import Iterator

import pytest

from tests.models.qwen4_exp.experimental.megakernel.cpu_memory import (
    _reclaim_cpu_jax_memory,
)


@pytest.fixture(autouse=True, scope="module")
def _reclaim_cpu_memory_per_module() -> Iterator[None]:
    """Frees each module's compiled CPU programs before the next module runs:
    one pytest process runs a CI shard's kernel test files, whose interpreted
    kernels would otherwise exhaust XLA:CPU's JIT."""
    yield
    _reclaim_cpu_jax_memory()
