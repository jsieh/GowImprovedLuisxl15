#!/usr/bin/env python3
"""Apply the DLL loading changes to the pinned v0.1.5 source bundle."""

from pathlib import Path
import sys


def replace_once(path: Path, old: str, new: str) -> None:
    source = path.read_text()
    if source.count(old) != 1:
        raise SystemExit(f"expected exactly one patch location in {path}: {old[:80]!r}")
    path.write_text(source.replace(old, new, 1))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: apply-runtime-dll.py <v0.1.5-source-dir>")
    root = Path(sys.argv[1])

    render_hook = root / "runtime/vitart/render_hook.cpp"
    replace_once(
        render_hook,
        '''std::string requested() {
    if (const char *e = std::getenv("VITART_RENDERHOOK")) return e; // env wins, like the other VITART_* knobs
    return vt::ini_string("renderhook", "");
}''',
        '''std::string requested() {
    if (const char *e = std::getenv("VITART_RENDERHOOK")) return e; // env wins, like the other VITART_* knobs
    const std::string dll = vt::ini_string("dll", "");
    if (!dll.empty()) return dll;
    return vt::ini_string("renderhook", "");
}''',
    )
    replace_once(
        render_hook,
        '''bool is_so(const char *n) {
    const size_t len = std::strlen(n);
    return len > 3 && std::strcmp(n + len - 3, ".so") == 0;
}
''',
        '''bool is_so(const char *n) {
    const size_t len = std::strlen(n);
    return len > 3 && std::strcmp(n + len - 3, ".so") == 0;
}

bool is_dll(const char *n) {
    const size_t len = std::strlen(n);
    return (len > 4 && std::strcmp(n + len - 4, ".dll") == 0) ||
           std::strcmp(n, "libonnxruntime.so") == 0;
}
''',
    )
    replace_once(
        render_hook,
        '''// "librh_demo.so" -> where to look. Android's dlopen refuses .so on shared storage (noexec), so the Java side copies
// <game>/data/renderhook/*.so into files/renderhook/ and sets VITART_RENDERHOOK_DIR before the game starts.
std::string resolve(const std::string &name) {
    if (name.find('/') != std::string::npos) return name; // explicit path: use as given
''',
        '''// "librh_demo.so" -> where to look. Android's dlopen refuses code on shared storage (noexec), so the Java side
// copies plugins into app-private storage before loading them.
std::string resolve(const std::string &name) {
    if (name.find('/') != std::string::npos) return name; // explicit path: use as given
    const bool dll = name.size() > 4 && name.compare(name.size() - 4, 4, ".dll") == 0;
    if (dll) {
        if (const char *dir = std::getenv("VITART_DLL_DIR")) {
            if (*dir) {
                std::string p = dir;
                if (p.back() != '/') p += '/';
                p += name;
                if (file_exists(p)) return p;
            }
        }
        const std::string p = vt::data_path() + "/dll/" + name;
        if (file_exists(p)) return p;
        return name;
    }
''',
    )
    replace_once(
        render_hook,
        '''    stage_plugins();
    g_path = resolve(name);''',
        '''    stage_plugins();
    stage_dlls();
    g_path = resolve(name);''',
    )
    replace_once(
        render_hook,
        '''    setenv("VITART_RENDERHOOK_DIR", dst.c_str(), 1);
#endif
}

// "librh_demo.so" -> where to look.''',
        '''    setenv("VITART_RENDERHOOK_DIR", dst.c_str(), 1);
#endif
}

void stage_dlls() {
#ifdef __ANDROID__
    const char *set = std::getenv("VITART_DLL_DIR");
    if (set && *set) return;
    char cwd[1024];
    if (!getcwd(cwd, sizeof cwd)) return;
    const std::string dst = std::string(cwd) + "/dll/", src = vt::data_path() + "/dll/";
    mkdir(dst.c_str(), 0700);
    if (DIR *d = opendir(dst.c_str())) {
        while (dirent *e = readdir(d))
            if (is_dll(e->d_name)) std::remove((dst + e->d_name).c_str());
        closedir(d);
    }
    if (DIR *d = opendir(src.c_str())) {
        while (dirent *e = readdir(d))
            if (is_dll(e->d_name) && !copy_file(src + e->d_name, dst + e->d_name))
                vt::logf("renderhook: could not copy DLL %s to %s", e->d_name, dst.c_str());
        closedir(d);
    }
    setenv("VITART_DLL_DIR", dst.c_str(), 1);
#endif
}

// "librh_demo.so" -> where to look.''',
    )

    activity = root / "android/app/src/main/java/com/luisxl/gowcollection/GameActivity.java"
    replace_once(
        activity,
        '''        prepararRenderHook(raiz); // <pasta>/data/renderhook/*.so -> files/renderhook/ (o dlopen recusa .so do armazenamento comum)
''',
        '''        prepararRenderHook(raiz); // <pasta>/data/renderhook/*.so -> files/renderhook/
        prepararDlls(raiz); // <pasta>/data/dll/*.dll -> files/dll/
''',
    )
    replace_once(
        activity,
        '''    // o link.hlevars.txt vai no APK (casa com as bibliotecas desta versão)
''',
        '''    private void prepararDlls(File raiz) {
        File dst = new File(getFilesDir(), "dll");
        try {
            //noinspection ResultOfMethodCallIgnored
            dst.mkdirs();
            File[] velhos = dst.listFiles((d, n) -> n.endsWith(".dll") || n.equals("libonnxruntime.so"));
            if (velhos != null) for (File v : velhos) //noinspection ResultOfMethodCallIgnored
                v.delete();
            File[] novos = new File(raiz, "data/dll").listFiles(
                    (d, n) -> n.endsWith(".dll") || n.equals("libonnxruntime.so"));
            if (novos != null)
                for (File s : novos) {
                    File d = new File(dst, s.getName());
                    java.nio.file.Files.copy(s.toPath(), d.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                    //noinspection ResultOfMethodCallIgnored
                    d.setReadOnly();
                }
            nativeSetenv("VITART_DLL_DIR", dst.getPath() + "/");
        } catch (Exception ignorada) {
            // sem a cópia, o nativo só não acha a DLL e o jogo segue normal
        }
    }

    // o link.hlevars.txt vai no APK (casa com as bibliotecas desta versão)
''',
    )

    build_script = root / "scripts/build-renderhook.sh"
    replace_once(
        build_script,
        '''# <nome> is the basename of the FIRST source (rh_demo.c -> librh_demo.so). Variables: ANDROID_NDK (same default as
# build-android-runtime.sh), OPT (default -O2), OUT (default build/renderhook).
''',
        '''# By default, <nome> is the basename of the FIRST source (rh_demo.c -> librh_demo.so). PLUGIN_NAME, PLUGIN_PREFIX,
# PLUGIN_EXT, PLUGIN_DEST_DIR, PLUGIN_INCLUDE_DIRS, and PLUGIN_EXTRA_LIBS can override build inputs.
# Variables: ANDROID_NDK (same default as build-android-runtime.sh), OPT (default -O2), OUT (default build/renderhook).
''',
    )
    replace_once(
        build_script,
        '''NAME="$(basename "${1%.*}")"
SO="$OUT/lib$NAME.so"
''',
        '''NAME="${PLUGIN_NAME:-$(basename "${1%.*}")}"
PREFIX="${PLUGIN_PREFIX-lib}"
EXT="${PLUGIN_EXT-.so}"
SO="$OUT/$PREFIX$NAME$EXT"
''',
    )
    replace_once(
        build_script,
        '''SO="$OUT/$PREFIX$NAME$EXT"
''',
        '''SO="$OUT/$PREFIX$NAME$EXT"
PLUGIN_INCLUDE_ARGS=()
IFS=: read -r -a PLUGIN_INCLUDE_DIRS_ARRAY <<< "${PLUGIN_INCLUDE_DIRS:-}"
for include_dir in "${PLUGIN_INCLUDE_DIRS_ARRAY[@]}"; do
  [ -n "$include_dir" ] && PLUGIN_INCLUDE_ARGS+=("-I$include_dir")
done
''',
    )
    replace_once(
        build_script,
        '''    *.cpp) "$TC/clang++" $T -std=c++20 ${OPT:--O2} -fPIC -fvisibility=hidden -DVK_NO_PROTOTYPES -Wall -fno-exceptions -fno-rtti -Iruntime/vitart -c "$src" -o "$o"; CPP=1 ;;''',
        '''    *.cpp) "$TC/clang++" $T -std=c++20 ${OPT:--O2} -fPIC -fvisibility=hidden -DVK_NO_PROTOTYPES -Wall -fno-exceptions -fno-rtti -pthread -Iruntime/vitart ${PLUGIN_INCLUDE_ARGS[@]+"${PLUGIN_INCLUDE_ARGS[@]}"} -c "$src" -o "$o"; CPP=1 ;;''',
    )
    replace_once(
        build_script,
        '''if [ "$CPP" = 1 ]; then LD="$TC/clang++"; EXTRA=(-static-libstdc++); fi''',
        '''if [ "$CPP" = 1 ]; then LD="$TC/clang++"; EXTRA=(-static-libstdc++ -pthread); fi
''',
    )
    replace_once(
        build_script,
        '''"${OBJS[@]}"''',
        '''"${OBJS[@]}" ${PLUGIN_EXTRA_LIBS:-}''',
    )
    replace_once(
        build_script,
        '''-Wl,--no-undefined -Wl,-soname,"lib$NAME.so"''',
        '''-Wl,--no-undefined -Wl,-soname,"$PREFIX$NAME$EXT"''',
    )
    replace_once(
        build_script,
        '''echo "  1) copie para <pasta do jogo>/data/renderhook/"
echo "  2) <pasta do jogo>/data/vitart_options.ini:   renderhook=lib$NAME.so"
''',
        '''echo "  1) copie para <pasta do jogo>/${PLUGIN_DEST_DIR:-data/renderhook}/$(basename "$SO")"
if [ "$EXT" = ".dll" ]; then
  echo "  2) <pasta do jogo>/data/vitart_options.ini:   dll=$(basename "$SO")"
else
  echo "  2) <pasta do jogo>/data/vitart_options.ini:   renderhook=$(basename "$SO")"
fi
''',
    )


if __name__ == "__main__":
    main()
