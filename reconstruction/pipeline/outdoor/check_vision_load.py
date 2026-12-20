"""Check vision template with synthetic images. Does not load the model or run inference."""
from coreio import *
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration,AutoProcessor,AutoConfig
from weights import root
processor=AutoProcessor.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
config=AutoConfig.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
im=Image.new('RGB',(930,300),'#b2caca')
chat=[{'role':'system','content':[{'type':'text','text':'Building.'}]},{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':'Inspect.'}]}]
prompt=processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
batch=processor(text=[prompt],images=[im],return_tensors='pt',padding=True)
print(config.model_type,batch.keys() if False else list(batch),batch['input_ids'].shape,batch.get('image_grid_thw'))
assert batch['pixel_values'].ndim>=2 and config.model_type=='qwen3_vl'
