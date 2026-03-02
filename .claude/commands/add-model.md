Add support for model $ARGUMENTS to the pipeline.

Steps:
1. Add LoRA target modules to LORA_TARGET_MODULES in src/training/model_setup.py
2. Create a default training recipe in configs/recipes/
3. Add to the supported models table in README.md
4. Test that the model loads correctly with the new config
