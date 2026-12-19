import torch
from torch import nn
from transformers import AutoProcessor, AutoModelForImageTextToText

class SmolVLM2Wrapper(nn.Module):

    def __init__(self): 

        super().__init__()

        self.model_path = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            _attn_implementation="flash_attention_2"
        )

        # freeze weights
        self.requires_grad_(False)
        
        # enforce eval mode
        self.train(False)
        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train(self, mode: bool = True):
        super().train(False)
        return self
        

    def forward(self,
                *,
                instructions: str,
                images: tuple[torch.Tensor, ...]):
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{instructions}"},
                    {"type": "image"},
                    {"type": "image"},            
                ]
            },
        ]

        # str => `'<|im_start|>User: pick up the ball!<image><image><end_of_utterance>\n'`
        prompt = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=False,
            # return_dict=False,
            # return_tensors="pt",
        )

        # [H, W, C] => [C, H, W]
        images = tuple(image.permute(2,0,1) for image in images)
        # inputs.keys => ['input_ids', 'attention_mask', 'pixel_values', 'pixel_mask']
        inputs = self.processor(text=prompt, 
                                images=images, 
                                add_special_tokens=False, 
                                return_tensors="pt").to(self.model.device)

        # self.model.model => backbone 
        with torch.no_grad():
            vlm_tokens = self.model.model(**inputs, use_cache=False)
        
        vlm_tokens = vlm_tokens.last_hidden_state
        attention_mask = inputs["attention_mask"]
        
        return vlm_tokens, attention_mask