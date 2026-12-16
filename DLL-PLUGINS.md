# Android DLL-named plugins

The Android runtime can load a selected renderhook plugin from
`<game folder>/data/dll/`. Copy the DLL, model, shader, and runtime library from
the `build/dll` artifact directory into that directory, then set
`dll=reflection_ai.dll` in `<game folder>/data/vitart_options.ini`.

Despite the `.dll` suffix, Android plugins must be 64-bit ARM ELF shared
libraries, not Windows PE DLLs. They must export `vt_renderhook_entry` and use
the `runtime/vitart/render_hook.h` ABI from the v0.1.5 source. The app copies
the plugin and ONNX Runtime dependency into its private files directory before
loading them.

The build exports the uploaded SegFormer ADE20K checkpoint to ONNX. At runtime,
the DLL runs inference asynchronously every eight game frames, uses class `3`
(`floor`), and blends a screen-space reflection where the predicted floor mask
has confidence. The model input is resized to 512×512 and normalized using
`preprocessor_config.json`. `ai_reflection_horizon` (default `0.52`) and
`ai_reflection_strength` (default `0.70`) are optional settings. Set the
runtime's separate `reflection=0` option to avoid layering its depth-based SSR
on top of the AI reflection.
