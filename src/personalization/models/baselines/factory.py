import os
import torch
from personalization.personalization_config import PersonalizationConfig

class BaselineFactory:
    def __init__(self, config: PersonalizationConfig):
        self.config = config
        self.cache_dir = config.model.cache_dir

    @staticmethod
    def _get_bnb_config():
        from transformers import BitsAndBytesConfig
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    

    @staticmethod
    def get_specific_layer_names(model):
        from transformers import Conv1D

        # Only Linear layers are valid LoRA targets for transformers
        TARGET_TYPES = (torch.nn.Linear, torch.nn.Conv2d, Conv1D)

        # Modules to explicitly skip (not useful to LoRA-ify)
        SKIP_NAMES = {"lm_head"}

        layer_names = set()

        for name, module in model.named_modules():
            if not isinstance(module, TARGET_TYPES):
                continue

            leaf_name = name.split(".")[-1]

            if not leaf_name or leaf_name in SKIP_NAMES:
                continue

            layer_names.add(leaf_name)

        return sorted(layer_names)

    @classmethod
    def get_model_and_tokenizer(cls, cfg, adapter_path: str = None):
        """
        The main entry point for model loading.
        Args:
            cfg: The merged configuration object.
            adapter_path: Path to existing adapter (e.g. SFT weights). 
                         If None, a fresh LoRA is initialized.
        """
        if cfg.model.use_unsloth:
            return cls._load_unsloth(cfg, adapter_path)
        return cls._load_standard(cfg, adapter_path)
        
    @classmethod
    def _load_unsloth(cls, cfg, adapter_path):
        print(f"--- Loading Unsloth Model: {cfg.model.model_name} ---")
        import unsloth
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model.model_name,
            max_seq_length=cfg.training.max_length,
            load_in_4bit=True,
#            fast_inference = True,
            #dtype = "auto", #Auto detection
            cache_dir=cfg.model.cache_dir,
        )

        if adapter_path:
            # SCENARIO: DPO on already pretrained SFT model
            print(f"--- Unsloth: Attaching SFT adapter from {adapter_path} ---")
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
        else:
            # SCENARIO: SFT on Base OR Direct DPO on Base
            print("--- Unsloth: Initializing fresh LoRA weights ---")
            model = FastLanguageModel.get_peft_model(
                model,
                r=cfg.model.lora_rank,
                # target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                #                 "gate_proj", "up_proj", "down_proj"],
                target_modules=list(set(cls.get_specific_layer_names(model))),
                lora_alpha=cfg.model.lora_alpha,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=cfg.training.seed,
            )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()
        print(model.device)

        return model, tokenizer, None

    @classmethod
    def _load_standard(cls, cfg, adapter_path):
        print(f"--- Loading Standard HF Model: {cfg.model.model_name} ---")
        from transformers import AutoModelForCausalLM, AutoTokenizer
#        from accelerate import Accelerator
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

        from accelerate import PartialState
        device_map={"": PartialState().process_index}
        #device_index = Accelerator().process_index
        #device_map = {"": device_index}
#        accelerator = Accelerator()
        local_rank = os.getenv("LOCAL_RANK")
        device_string = "cuda:" + str(local_rank)
        
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model.model_name, 
            cache_dir=cfg.model.cache_dir,
            #use_fast=True
        )
        if cfg.evaluation.eval == True:
            # Use flash_attention_2 if available, otherwise fall back to sdpa (PyTorch 2.0+).
            try:
                import flash_attn  # noqa: F401
                _attn_impl = "flash_attention_2"
            except ImportError:
                _attn_impl = "sdpa"
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model.model_name,
                device_map="cuda:0",
                torch_dtype=torch.bfloat16,
                attn_implementation=_attn_impl,
                cache_dir=cfg.model.cache_dir,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model.model_name,
                device_map=device_map,
                dtype=torch.bfloat16,
                quantization_config=cls._get_bnb_config(),
                #device_map={'':device_string}, #device_map,
                #device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)},
                cache_dir=cfg.model.cache_dir,
            )
            model.config.use_cache = False
            model = prepare_model_for_kbit_training(model)
        
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            else:
                def make_inputs_require_grad(module, input, output):
                    output.requires_grad_(True)
                model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
        
        if adapter_path:
            # SCENARIO: DPO on already pretrained SFT model
            if cfg.evaluation.eval == True:
                print("Evaluation mode: Loading adapter in eval mode (non-trainable)")
                model = PeftModel.from_pretrained(model, adapter_path, adapter_name="lora", is_trainable=False)
                peft_config = None
            else:
                print(f"--- Standard: Attaching adapter from {adapter_path} ---")
                model = PeftModel.from_pretrained(model, adapter_path, adapter_name="train_lora", is_trainable=True)
                if cfg.training.baseline['strategy'] == "cl":
                    adapter_path = cfg.training.baseline["cl_adapter_path"]
                    print(f"Loading reference adapter...{adapter_path}")
                    model.load_adapter(cfg.training.baseline["cl_adapter_path"], adapter_name="reference_lora")
                    model.set_adapter("train_lora")

                elif cfg.training.baseline['strategy'] == "sft+dpo":
                    print(f"Loading reference adapter...{adapter_path}")

                    model.load_adapter(adapter_path, adapter_name="reference_lora")
                    model.set_adapter("train_lora")
                print(model.active_adapters)
                print(f"Available adapters: {list(model.peft_config.keys())}")
                for name, param in model.named_parameters():
                    if "train_lora" in name:
                        param.requires_grad = True
                    elif "reference_lora" in name:
                        param.requires_grad = False
                peft_config = None
        else:
            if cfg.evaluation.eval == False:
                # SCENARIO: SFT on Base OR Direct DPO on Base
                print("--- Standard: Initializing fresh LoRA weights ---")
                names = cls.get_specific_layer_names(model)
                print("Raw names:", names)
                print("After set:", sorted(set(names)))
                print("Empty strings?", "" in names)
                peft_config = LoraConfig(
                    r=cfg.model.lora_rank,
                    lora_alpha=cfg.model.lora_alpha,
                    lora_dropout=cfg.model.lora_dropout,
                    # target_modules=list(set(cls.get_specific_layer_names(model))),
                    target_modules=names,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                #base_model.enable_input_require_grads()
                #model = get_peft_model(base_model, peft_config)
            else:
                peft_config = None
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
 #       model = accelerator.prepare(model)
        #model.enable_input_require_grads()
        #model.gradient_checkpointing_enable()
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters() 
        print(model.device) 
        return model, tokenizer, peft_config
