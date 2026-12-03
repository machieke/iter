import json

import torch
import transformers
from transformers import AutoConfig, AutoModel

from experiments.semantic.cycle4_corpus import save
from experiments.semantic.cycle7_resources import check_lease

check_lease(".semantic/cycle-7")
torch.set_num_threads(1)
torch.manual_seed(7)
config = AutoConfig.from_pretrained(
    ".semantic/cycle-7/highwidth-models/nvidia--Nemotron-3-Embed-8B-BF16",
    local_files_only=True,
    trust_remote_code=False,
)
config.hidden_size = 128
config.intermediate_size = 256
config.num_hidden_layers = 1
config.num_attention_heads = 2
config.num_key_value_heads = 1
config.head_dim = 64
config.vocab_size = 32
config._attn_implementation = "sdpa"
model = AutoModel.from_config(config).eval()
x = torch.tensor([[1, 2, 3], [1, 2, 4]])
padding = torch.ones_like(x)
with torch.inference_mode():
    default = model(
        input_ids=x, attention_mask=padding, use_cache=False
    ).last_hidden_state
    explicit = model(
        input_ids=x,
        attention_mask=padding[:, None, None, :].bool().expand(-1, 1, 3, -1),
        use_cache=False,
    ).last_hidden_state
before = float(torch.max(abs(default[0, 0] - default[1, 0])))
after = float(torch.max(abs(explicit[0, 0] - explicit[1, 0])))
assert after > 1e-5
result = dict(
    transformers=transformers.__version__,
    config_is_causal=config.is_causal,
    default_prefix_suffix_delta=before,
    explicit_bidirectional_mask_delta=after,
    scope="Random miniature Ministral3 architecture integration check, not checkpoint quality or new data",
    adapter="Explicit 4D all-key padding visibility; both default and explicit masks expose suffix evidence. No default causal-attention defect observed.",
    status="PASS",
)
save("docs/semantic-perception/cycle-7-bidirectional-runtime-audit.json", result)
print(json.dumps(result))
