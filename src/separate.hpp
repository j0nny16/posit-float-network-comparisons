#pragma once
// separate.hpp: posits without LibTorch. LibTorch for cards of AMD brings a ROCm of its own, which hides the card from
// OpenCL. So build.sh builds compare-posits and gan-posits there, too, the same programs without LibTorch, and
// compare and gan hand over to them if all types are posits.
// Not with POSIT_USE=cpu, nor with POSIT_SEPARATE=0 or POSIT_OPENCL, which stand for other ways to the card
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
#include <unistd.h>

inline void hand_over_posits([[maybe_unused]] char** argv, [[maybe_unused]] const std::vector<std::string>& types) {
#ifdef WITH_LIBTORCH
	const auto is = [](const char* name, const char* value) { const char* const v = std::getenv(name); return v != nullptr && std::string(v) == value; };
	if (is("POSIT_USE", "cpu") || is("POSIT_SEPARATE", "0") || std::getenv("POSIT_OPENCL") != nullptr) return;
	std::error_code none;
	const std::string other = std::filesystem::read_symlink("/proc/self/exe", none).string() + "-posits";
	if (none || access(other.c_str(), X_OK) != 0) return;
	const auto posits = std::count_if(types.begin(), types.end(), [](const std::string& t) { return t.rfind("posit", 0) == 0; });
	if (posits == 0) return;
	if (std::size_t(posits) != types.size()) {
		std::fprintf(stderr, "Posits and floats together: LibTorch may hide the card from the posits. One command for each is safer\n");
		return;
	}
	std::printf("Without LibTorch, which can hide the card from posits\n");
	std::fflush(stdout);
	execv(other.c_str(), argv);
	std::perror(other.c_str());                           // and this program goes on
#endif
}
