#pragma once
// halves.hpp: the two floats of 16 bits, and floats of any other length, as formats of rounded/formats.hpp in PositNN, rounded to nearest with subnormals.
// float16 becomes infinite beyond 65504, bfloat16 has the range of float32
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <positnn/rounded/formats.hpp>

inline float to_bfloat16(float x) {
	std::uint32_t u = rounded::bits_of(x);
	if ((u & 0x7fffffffu) > 0x7f800000u) return x;                       // NaN
	u += 0x7fffu + ((u >> 16) & 1u);
	return rounded::float_of(u & 0xffff0000u);
}
inline float to_float16(float x) { return float(static_cast<_Float16>(x)); }

// Any float of up to 16 bits: to nearest, ties to even, with subnormals. What is too large becomes the largest number, and no encoding is
// kept for infinities and NaN, as in the narrow formats of OCP MX: that is the best a float of this length can do
template<int exponent_bits, int fraction_bits> inline float to_small_float(float x) {
	constexpr int bias = (1 << (exponent_bits - 1)) - 1, lost = 23 - fraction_bits;
	constexpr std::uint32_t largest = std::uint32_t(std::min((1 << exponent_bits) - 1 - bias, 127) + 127) << 23 | ((1u << fraction_bits) - 1) << lost;
	constexpr std::uint32_t normal = std::uint32_t(1 - bias + 127) << 23;        // the smallest number that is not subnormal
	const std::uint32_t u = rounded::bits_of(x), a = u & 0x7fffffffu;
	if (a > 0x7f800000u) return x;                                        // NaN
	std::uint32_t r;
	if (a >= normal || exponent_bits == 8) r = std::min((a + (1u << (lost - 1)) - 1 + (a >> lost & 1u)) & ~((1u << lost) - 1), largest);
	else {
		const float shift = rounded::float_of(std::uint32_t(lost + 1 - bias + 127) << 23 | 1u << 22);        // floats here lie as far apart as the subnormals
		r = rounded::bits_of((rounded::float_of(a) + shift) - shift);
	}
	return rounded::float_of(r | (u & 0x80000000u));
}

// Before the names are parsed. fp12e5: 12 bits, 5 of them for the exponent. fp7e3m: the same with a power of two as the scale of every 32
// numbers, as mxfp8 has it. fp5e2n: a scale in E4M3 for every 16 numbers and one for the tensor, as nvfp4 has it. All from 4 to 14 bits
namespace narrow {
template<int bits, int e> void add() {
	const std::string name = "fp" + std::to_string(bits) + "e" + std::to_string(e);
	constexpr auto rounding = to_small_float<e, bits - 1 - e>;
	rounded::add_format(name, bits, rounding);
	if (e > 5) return;
	rounded::add_format(name + "m", bits, rounding);
	rounded::Format& f = rounded::known_formats()[name + "m"];
	f.scale = rounded::Scale::power;
	f.block = 32;
	f.top = (1 << e) - 1 - ((1 << (e - 1)) - 1);
	if (e > 3) return;
	rounded::add_format(name + "n", bits, rounding);
	rounded::Format& n = rounded::known_formats()[name + "n"];
	n.scale = rounded::Scale::fraction;
	n.block = 16;
	n.target = to_small_float<e, bits - 1 - e>(1e30f);
}
template<int bits, int... e> void add_all(std::integer_sequence<int, e...>) { ((e + 2 <= bits - 2 ? add<bits, (e + 2 <= bits - 2 ? e + 2 : 2)>() : void()), ...); }
template<int... bits> void add_lengths(std::integer_sequence<int, bits...>) { (add_all<bits + 4>(std::make_integer_sequence<int, 7>()), ...); }
}
inline void add_halves() {
	static const bool added = [] {
		rounded::add_format("bfloat16", 16, to_bfloat16);
		rounded::add_format("float16", 16, to_float16);
		narrow::add_lengths(std::make_integer_sequence<int, 11>());
		return true;
	}();
	(void)added;
}
