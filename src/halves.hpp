#pragma once
// halves.hpp: the two floats of 16 bits as formats of rounded/formats.hpp in PositNN, rounded to nearest with subnormals.
// float16 becomes infinite beyond 65504, bfloat16 has the range of float32
#include <cstdint>
#include <positnn/rounded/formats.hpp>

inline float to_bfloat16(float x) {
	std::uint32_t u = rounded::bits_of(x);
	if ((u & 0x7fffffffu) > 0x7f800000u) return x;                       // NaN
	u += 0x7fffu + ((u >> 16) & 1u);
	return rounded::float_of(u & 0xffff0000u);
}
inline float to_float16(float x) { return float(static_cast<_Float16>(x)); }

// once, before the names are parsed
inline void add_halves() {
	static const bool added = (rounded::add_format("bfloat16", 16, to_bfloat16), rounded::add_format("float16", 16, to_float16), true);
	(void)added;
}
