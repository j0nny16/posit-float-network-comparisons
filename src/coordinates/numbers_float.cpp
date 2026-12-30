// numbers_float.cpp: numbers.hpp for floats, and for floats with rounded operands
#include <algorithm>
#include <bit>
#include <immintrin.h>
#include "../halves.hpp"
#include "formulas.hpp"

// Up to 16 bits in a float: every operation is computed in float32 and rounded, which gives the nearest number for + - * / and the root
template<float (*to_nearest)(float)> struct Small {
	float v = 0;
	Small() = default;
	explicit Small(float x) : v(round(x)) {}
	explicit Small(double x) : v(round(odd(x))) {}
	explicit Small(int x) : Small(float(x)) {}
	explicit operator double() const { return double(v); }
	explicit operator float() const { return v; }
	friend Small operator+(Small a, Small b) { return Small(a.v + b.v); }
	friend Small operator-(Small a, Small b) { return Small(a.v - b.v); }
	friend Small operator*(Small a, Small b) { return Small(a.v * b.v); }
	friend Small operator/(Small a, Small b) { return Small(a.v / b.v); }
	Small operator-() const { Small r; r.v = -v; return r; }
	friend Small sqrt(Small a) { return Small(std::sqrt(a.v)); }
	friend Small fma(Small a, Small b, Small c) { return a * b + c; }
	friend Small fmma(Small a, Small b, Small c, Small d) { return a * b + c * d; }
	friend Small sin(Small a) { return Small(std::sin(a.v)); }
	friend Small cos(Small a) { return Small(std::cos(a.v)); }
	friend Small tanh(Small a) { return Small(std::tanh(a.v)); }

private:
	// a double as a float whose last bit tells of bits that were lost, so that rounding again is right
	static float odd(double x) {
		const float f = float(x);
		if (double(f) == x || !std::isfinite(f)) return f;
		const std::uint32_t b = std::bit_cast<std::uint32_t>(f);
		const bool away = std::fabs(double(f)) > std::fabs(x);
		return std::bit_cast<float>((away ? b - 1 : b) | 1u);
	}
	static float round(float x) { return to_nearest(x); }
};

namespace {
// c[rows][columns] = addend + a b^T, with sums in Sum. The numbers of a and b are found as Product says. A sum is taken in
// parts of 256 terms whatever the number of threads is
template<class Sum, class From, class Row, class Column, class Store>
void multiply(std::size_t rows, std::size_t columns, std::size_t terms, const From* a, const From* b, Row a_at, Column b_at, Store store) {
	typedef Sum Lanes __attribute__((vector_size(32), aligned(alignof(Sum)), may_alias));
	constexpr std::size_t lanes = 32 / sizeof(Sum), panel = 2 * lanes, part = 256, high = 6;
	const std::size_t panels = (columns + panel - 1) / panel;
	std::vector<Sum> packed(panels * panel * terms);
	parallel_blocks(panels, std::max<std::size_t>(1, 16384 / (terms * panel + 1)), 1, [&](std::size_t begin, std::size_t end) {
		for (std::size_t p = begin; p < end; ++p) for (std::size_t k = 0; k < terms; ++k) for (std::size_t j = 0; j < panel; ++j)
			packed[(p * terms + k) * panel + j] = p * panel + j < columns ? Sum(b[b_at(p * panel + j, k)]) : Sum(0);
	});
	parallel_blocks(rows, std::max<std::size_t>(high, 200000 / (terms * columns + 1)), high, [&](std::size_t begin, std::size_t end) {
		std::vector<Sum> left(high * part), sums(high * panels * panel);
		for (std::size_t i = begin; i < end; i += high) {
			const std::size_t m = std::min(high, end - i);
			std::fill(sums.begin(), sums.end(), Sum(0));
			for (std::size_t first = 0; first < terms; first += part) {
				const std::size_t depth = std::min(part, terms - first);
				for (std::size_t r = 0; r < high; ++r) for (std::size_t k = 0; k < depth; ++k) left[r * part + k] = r < m ? Sum(a[a_at(i + r, first + k)]) : Sum(0);
				for (std::size_t p = 0; p < panels; ++p) {
					const Sum* const right = packed.data() + (p * terms + first) * panel;
					Lanes x[high] = {}, y[high] = {};
					for (std::size_t k = 0; k < depth; ++k) {
						const Lanes l = *reinterpret_cast<const Lanes*>(right + k * panel), h = *reinterpret_cast<const Lanes*>(right + k * panel + lanes);
						#pragma GCC unroll 6
						for (std::size_t r = 0; r < high; ++r) { const Sum v = left[r * part + k]; x[r] += v * l; y[r] += v * h; }
					}
					for (std::size_t r = 0; r < high; ++r) {
						Sum* const to = sums.data() + (r * panels + p) * panel;
						*reinterpret_cast<Lanes*>(to) += x[r];
						*reinterpret_cast<Lanes*>(to + lanes) += y[r];
					}
				}
			}
			for (std::size_t r = 0; r < m; ++r) store(i + r, sums.data() + r * panels * panel);
		}
	});
}

template<class T, class Sum>
class Floats : public formulas::With<T> {
	using Base = formulas::With<T>;
protected:
	using Base::of; using Base::to;
public:
	using Base::Base;
	void product(const Product& p, const void* a, const void* b, const void* addend, void* c) const override {
		multiply<Sum>(p.rows, p.columns, p.terms, of(a), of(b), [&](std::size_t i, std::size_t k) { return i * p.a_row + k * p.a_column; }, [&](std::size_t j, std::size_t k) { return j * p.b_row + k * p.b_column; },
			[&](std::size_t i, const Sum* sums) { for (std::size_t j = 0; j < p.columns; ++j) to(c)[i * p.columns + j] = T(addend ? sums[j] + Sum(of(addend)[j]) : sums[j]); });
	}
	void column_sums(std::size_t rows, std::size_t columns, const void* x, void* sums) const override {
		std::vector<Sum> all(columns), some(columns);
		for (std::size_t first = 0; first < rows; first += 256) {
			std::fill(some.begin(), some.end(), Sum(0));
			for (std::size_t i = first; i < std::min(rows, first + 256); ++i) for (std::size_t j = 0; j < columns; ++j) some[j] += Sum(of(x)[i * columns + j]);
			for (std::size_t j = 0; j < columns; ++j) all[j] += some[j];
		}
		for (std::size_t j = 0; j < columns; ++j) to(sums)[j] = T(all[j]);
	}
	double dot(std::size_t n, const void* x, const void* y) const override {
		constexpr std::size_t lanes = 16;
		Sum all = 0;
		for (std::size_t first = 0; first < n; first += 1024) {
			const std::size_t end = std::min(n, first + 1024);
			Sum some[lanes] = {};
			std::size_t i = first;
			for (; i + lanes <= end; i += lanes) for (std::size_t j = 0; j < lanes; ++j) some[j] += Sum(of(x)[i + j]) * Sum(of(y)[i + j]);
			for (; i < end; ++i) some[i % lanes] += Sum(of(x)[i]) * Sum(of(y)[i]);
			for (std::size_t w = lanes / 2; w > 0; w /= 2) for (std::size_t j = 0; j < w; ++j) some[j] += some[j + w];
			all += some[0];
		}
		return double(T(all));
	}
};

class Rounded final : public Floats<float, float> {
public:
	explicit Rounded(const std::string& name) : Floats("emu_" + name), format((add_halves(), rounded::parse_format(name))) {}
	void product(const Product& p, const void* a, const void* b, const void* addend, void* c) const override {
		// blocks go along the sums
		const auto operand = [&](const void* x, std::size_t lines, std::size_t line, std::size_t step) {
			std::vector<float> y(lines * p.terms);
			formulas::parts(lines, [&](std::size_t first, std::size_t n) { for (std::size_t i = first; i < first + n; ++i) for (std::size_t k = 0; k < p.terms; ++k) y[i * p.terms + k] = of(x)[i * line + k * step]; });
			rounded::round(format, lines, p.terms, 1, y.data(), y.data());
			return y;
		};
		const std::vector<float> left = operand(a, p.rows, p.a_row, p.a_column), right = operand(b, p.columns, p.b_row, p.b_column);
		Floats::product({ p.rows, p.columns, p.terms, p.terms, 1, p.terms, 1 }, left.data(), right.data(), addend, c);
	}
private:
	const rounded::Format format;
};
}

std::unique_ptr<Numbers> make_float_numbers(const std::string& name) {
	if (name == "float64") return std::make_unique<Floats<double, double>>(name);
	if (name == "float32") return std::make_unique<Floats<float, float>>(name);
	if (name == "float32e") return std::make_unique<Floats<float, double>>(name);
	if (name == "float16") return std::make_unique<Floats<Small<to_float16>, float>>(name);
	if (name == "bfloat16") return std::make_unique<Floats<Small<to_bfloat16>, float>>(name);
	// as in halves.hpp: fp12e4 has 12 bits, 4 of them for the exponent
#define NARROW(bits, e) if (name == "fp" #bits "e" #e) return std::make_unique<Floats<Small<to_small_float<e, bits - 1 - e>>, float>>(name);
	NARROW(14, 4) NARROW(14, 5) NARROW(13, 4) NARROW(13, 5) NARROW(12, 3) NARROW(12, 4) NARROW(12, 5) NARROW(12, 6) NARROW(10, 3) NARROW(10, 4) NARROW(10, 5) NARROW(8, 3) NARROW(8, 4) NARROW(8, 5)
#undef NARROW
	if (name.starts_with("emu_")) return std::make_unique<Rounded>(name.substr(4));
	return nullptr;
}
