# Third-party code

This directory holds unmodified copies of external libraries, so builds work offline and always use the same versions. Do not edit these files. Replace the whole copy to update a library.

## spdlog

| | |
| --- | --- |
| Version | 1.15.2 |
| Source | https://github.com/gabime/spdlog/archive/refs/tags/v1.15.2.tar.gz |
| Archive SHA-256 | `7a80896357f3e8e920e85e92633b14ba0f229c506e6f978578bdc35ba09e9a5d` |
| License | MIT, see [spdlog/LICENSE](spdlog/LICENSE) |
| Kept | `CMakeLists.txt`, `cmake/`, `include/`, `src/`, `LICENSE` |

[cmake/Dependencies.cmake](../cmake/Dependencies.cmake) builds it with spdlog's own CMake script.

To update, set the new version, check the archive hash against the release, and replace the copy from the repository root:

```bash
version=1.15.2
curl -L -o /tmp/spdlog.tar.gz "https://github.com/gabime/spdlog/archive/refs/tags/v$version.tar.gz"
sha256sum /tmp/spdlog.tar.gz
rm -rf third_party/spdlog && mkdir -p third_party/spdlog
tar -xzf /tmp/spdlog.tar.gz -C third_party/spdlog --strip-components=1 \
    "spdlog-$version"/{CMakeLists.txt,cmake,include,src,LICENSE}
```

Then update the version and hash in this file.
