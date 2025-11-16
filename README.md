# CPU Shader Renderer

A small experiment inspired by **Tsoding's CPU shader rendering idea**.  
The goal is to reproduce a fragment-shader-like visual effect entirely on CPU and output it as a sequence of PPM frames, which can later be encoded into a video.

Thanks to Tsoding for the original idea — after following his approach, I managed to improve the clarity of the final generated video.

---

## Features

- Pure C++ CPU implementation of a GLSL-style shader.
- Generates `output-XXX.ppm` frames (240 in total by default).
- Frames can be encoded into a high-quality video using FFmpeg.
- Simple vector math types (`vec2`, `vec4`) and operator overloads for shader-like syntax.

---

## Build

```bash
g++ -O2 shader_cpu.cpp -o shader_cpu
