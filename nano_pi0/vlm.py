import torch
from torch import nn
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.utils.hub import cached_file, extract_commit_hash
from typing import Tuple, List

class SmolVLM2Wrapper(nn.Module):

    def __init__(self, *, revision: str | None = None):
        """Pin both the processor and frozen backbone to the same Hub snapshot."""
        super().__init__()

        self.model_path = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        config_path = cached_file(self.model_path, "config.json", revision=revision)
        self.revision = extract_commit_hash(config_path, None)
        if not self.revision:
            raise ValueError("Could not resolve the frozen VLM revision")
        self.processor = AutoProcessor.from_pretrained(self.model_path, revision=self.revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            revision=self.revision,
            dtype=torch.bfloat16,
            _attn_implementation="flash_attention_2"
        )

        # The multimodal backbone returns tokens at the text decoder's width.
        self.d_vlm = self.model.config.text_config.hidden_size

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
                instructions: List[str],
                images: Tuple[torch.Tensor, ...]):
        
        # messages = [] 
        messages = [[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{instruction}"},
                        {"type": "image"},
                        {"type": "image"},            
                    ]
            }] for instruction in instructions]

        # str => `'<|im_start|>User: pick up the ball!<image><image><end_of_utterance>\n'`
        prompt = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=False,
            # return_dict=False,
            # return_tensors="pt",
        )

        # print(f"type(prompt): {type(prompt)}")
        # print(f"len(prompt): {len(prompt)}")
        # print(f"prompt => ")
        # for text in prompt:
        #     print(f"{text}")
        
        # [B, H, W, C] => [B, C, H, W]; then one list of cameras per batch row for the processor.
        cameras_nchw = tuple(image.permute(0, 3, 1, 2) for image in images)
        # Example with three samples and two cameras:
        # [
        #     [Tensor(C, H, W), Tensor(C, H, W)],  # Sample 0
        #     [Tensor(C, H, W), Tensor(C, H, W)],  # Sample 1
        #     [Tensor(C, H, W), Tensor(C, H, W)],  # Sample 2
        # ]
        images_for_processor: list[list[torch.Tensor]] = [
            list(sample) for sample in zip(*cameras_nchw, strict=True)
        ]

        # print(f"type(images_for_processor): {type(images_for_processor)}")
        # print(f"len(images_for_processor): {len(images_for_processor)}")
        # print(
        #     f"images_for_processor[0][0].shape: {images_for_processor[0][0].shape} "
        #     f"images_for_processor[1][0].shape: {images_for_processor[1][0].shape}"
        # )

        # inputs.keys => ['input_ids', 'attention_mask', 'pixel_values', 'pixel_mask']
        inputs = self.processor(text=prompt, 
                                images=images_for_processor,
                                images_kwargs={"size": {"longest_edge": 512}},
                                add_special_tokens=False, 
                                padding=True,
                                return_tensors="pt").to(self.model.device)

        # self.model.model => backbone 
        with torch.no_grad():
            vlm_tokens = self.model.model(**inputs, use_cache=False)
        
        vlm_tokens = vlm_tokens.last_hidden_state
        attention_mask = inputs["attention_mask"]
        
        return vlm_tokens, attention_mask

        return 0