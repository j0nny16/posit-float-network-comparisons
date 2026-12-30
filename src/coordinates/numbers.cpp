// numbers.cpp: finds formats by their names, and converts between them
#include <map>
#include <mutex>
#include <stdexcept>
#include <positnn/utils/parallel.hpp>
#include "numbers.hpp"

#define RUN(bits, es) std::unique_ptr<Numbers> make_numbers_##bits##_##es();
#include "coordinate_formats.inc"
#undef RUN

const Numbers& numbers(const std::string& name) {
	static std::mutex one;
	static std::map<std::string, std::unique_ptr<Numbers>> known;
	const std::lock_guard lock(one);
	std::unique_ptr<Numbers>& found = known[name];
#define RUN(bits, es) if (!found && name == "posit" #bits "_" #es) found = make_numbers_##bits##_##es();
#include "coordinate_formats.inc"
#undef RUN
	if (!found) found = make_float_numbers(name);
	if (!found) throw std::invalid_argument("This program has no format " + name);
	return *found;
}
std::vector<std::string> names_of_numbers() {
	std::vector<std::string> names = { "float64", "float32", "float32e", "float16", "bfloat16", "fp14e4", "fp14e5", "fp13e4", "fp13e5", "fp12e3", "fp12e4", "fp12e5", "fp12e6", "fp10e3", "fp10e4", "fp10e5", "fp8e3", "fp8e4", "fp8e5", "emu_mxfp8", "emu_mxfp6", "emu_mxfp4", "emu_nvfp4", "emu_posit<bits>_<es><scale>", "emu_fp<bits>e<exponent bits><m>" };
#define RUN(bits, es) names.push_back("posit" #bits "_" #es);
#include "coordinate_formats.inc"
#undef RUN
	return names;
}

void convert(std::size_t n, const Numbers& from, const void* x, const Numbers& to, void* y) {
	parallel_blocks(n, 4096, 64, [&](std::size_t begin, std::size_t end) {
		double space[512];
		for (std::size_t i = begin; i < end; i += 512) {
			const std::size_t m = std::min<std::size_t>(512, end - i);
			from.to_doubles(m, static_cast<const unsigned char*>(x) + i * from.bytes, space);
			to.from_doubles(m, space, static_cast<unsigned char*>(y) + i * to.bytes);
		}
	});
}
const Array& as(const Array& x, const Numbers& type, Array& space) {
	if (&x.type() == &type) return x;
	space.resize(type, x.size());
	convert(x.size(), x.type(), x.at(), type, space.at());
	return space;
}
