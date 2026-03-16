# smollerlm-for-bash

For those weirdos who see [llama2.c](https://github.com/karpathy/llama2.c), see the people who think "Hmmm... what if it ran entirely in SQLite?", and in response counter-think "Too hard! Thankfully Bash is for babies, how hard could it be?"... but then realize they forgot to include an operating system and userland with their Bash.

![](https://raw.githubusercontent.com/Daviljoe193/smollerlm-for-bash/refs/heads/main/its-a-wee-bit-slow.png)

___

### Useage

First, you need the dependencies (In a VENV, silly c:) to create the database.

`pip install torch transformers`

And then, you need to run (Note: This will pull in my beloved [SmollerLM2-10M-sftb](https://huggingface.co/mehmetkeremturkcan/SmollerLM2-10M-sftb) from [mehmetkeremturkcan](https://huggingface.co/mehmetkeremturkcan) on HuggingFace)

`python model_build.py`

...which'll set up the model folder with the tokenized prompt that's defined on line 15. Then just get some popcorn, queue up two movies on your streaming service of choice, and run...

`bash pain.sh`

That's... it, really. The default inference params are a temperature of 0.8, a top_p of 0.9, a top_k of 40, a min_p of 0.1, and a repetition penalty of 1.2 (At 10 million parameters, SmollerLM 10M really needs this), all of which are defined in the bash inference script. Also an sequence length, which is defined in the model builder script.

Also, no, the Ollama TUI isn't coming to something that takes 2 hours 2 minutes and 1 second to generate a short codeblock of dogshite. Teehee. :)
