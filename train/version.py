import torch
import transformers
print(torch.__version__)        # 2.6.0+cu121
print(torch.version.cuda)       # 12.1
print(torch.cuda.is_available())# True
print(transformers.__version__) # 4.41.2