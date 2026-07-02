import torch

from depth_anything_v2.dpt import DepthAnythingV2
import litert_torch

from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from litert_torch.quantize.pt2e_quantizer import get_symmetric_quantization_config, PT2EQuantizer
from litert_torch.quantize.quant_config import QuantConfig

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}
encoder = 'vits'
model = DepthAnythingV2(**model_configs[encoder])
state_dict = torch.load(f'checkpoints/depth_anything_v2_{encoder}.pth', map_location="cpu")
model.load_state_dict(state_dict)
model = model.to(DEVICE).eval()



sample_inputs = (torch.randn(1, 3, 518, 518), )
torch_output = model(*sample_inputs)

# taken from https://github.com/google-ai-edge/litert-torch/tree/main/docs/pytorch_converter#quantization
pt2e_quantizer = PT2EQuantizer().set_global(
    get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
)
pt2e_torch_model = torch.export.export(model, sample_inputs).module()

pt2e_torch_model = prepare_pt2e(pt2e_torch_model, pt2e_quantizer)
pt2e_torch_model(*sample_inputs)

pt2e_torch_model = convert_pt2e(pt2e_torch_model, fold_quantize=False)

# taken from https://developers.google.com/edge/litert/conversion/pytorch/overview
tflite_model = litert_torch.convert(pt2e_torch_model, sample_inputs, quant_config=QuantConfig(pt2e_quantizer=pt2e_quantizer))
tflite_model.export("depth_anything_v2_quantized.tflite")

print("conversion of torch model to .tflite is complete!")
