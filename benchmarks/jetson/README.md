# Jetson-side helpers (B4)

`encode_prompts.cpp` encodes prompts with TensorRT-Edge-LLM's own tokenizer, so the board can
check that the runtime tokenizes every frozen prompt exactly like the reference processor
(`benchmarks/scripts/check_jetson_tokens.py`). It links only the tokenizer's objects from the
runtime's core library (the CUDA objects in that library need a device link step this tool does
not need). Build on the board, from `~/basal-b4`:

```bash
R=trt-edgellm-0.10.0
mkdir -p tokobj && (cd tokobj && ar x ../$R/build/cpp/libedgellmCore.a \
  stringUtils.cpp.o utf8.cpp.o preTokenizer.cpp.o tokenEncoder.cpp.o tokenizer.cpp.o \
  tokenizerUtils.cpp.o unicodeData.cpp.o)
g++ -std=c++17 -O2 -I$R/cpp -I$R/3rdParty/nlohmannJson/include -I/usr/local/cuda/include \
  repo/benchmarks/jetson/encode_prompts.cpp tokobj/*.o -o encode_prompts \
  -L/usr/local/cuda/lib64 -lcudart -lnvinfer
```

Rebuild it after every runtime patch that touches the tokenizer.
