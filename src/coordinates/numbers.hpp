#pragma once
// numbers.hpp: arrays of numbers whose format is chosen when the program starts, so that every role of a network can have
// its own: posits, floats, and floats whose products have rounded operands (MX, NVFP4 and others of positnn/rounded).
//
// The formulas are in formulas.hpp, once for all formats: every operation is rounded to the format it computes in. What
// differs are the sums of products. Those of posits are exact and rounded once, as in PositNN. Those of floats are taken
//   float64          in float64
//   float32          in float32
//   float32e         in float64, rounded to float32 once: tells what the format does from what the exact sums do
//   float16, bfloat16   in float32, rounded once, as processors do it
//   fp12e4, ...      the same for 12 bits, 4 of them for the exponent. No hardware has these
//   emu_...          in float32, of operands rounded to that format. All else is computed in float32
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// c[i][j] = addend[j] + sum of a[i a_row + k a_column] b[j b_row + k b_column] over k < terms
struct Product {
	std::size_t rows, columns, terms, a_row, a_column, b_row, b_column;
};
enum class Activation { sine, tanh };

class Numbers {
public:
	virtual ~Numbers() = default;
	const std::string name;
	const std::size_t bytes;                             // of one number in memory

	// Every format here is exact in double
	virtual void from_doubles(std::size_t n, const double* x, void* y) const = 0;
	virtual void to_doubles(std::size_t n, const void* x, double* y) const = 0;

	virtual void product(const Product&, const void* a, const void* b, const void* addend, void* c) const = 0;     // addend may be null
	virtual void column_sums(std::size_t rows, std::size_t columns, const void* x, void* sums) const = 0;
	virtual double dot(std::size_t n, const void* x, const void* y) const = 0;
	virtual double largest(std::size_t n, const void* x) const = 0;                                                // of the absolute values

	virtual void combine(std::size_t n, const void* x, double alpha, const void* y, double beta, void* z) const = 0; // z = x alpha + y beta
	virtual void scale(std::size_t n, const void* x, double alpha, void* z) const = 0;                              // z = x alpha
	virtual void divide(std::size_t n, const void* x, double by, void* z) const = 0;                                // z = x / by

	// y = f(z), and the derivatives of f there. second and third may be null. The sine is that of omega z
	virtual void activate(Activation, double omega, std::size_t n, const void* z, void* y, void* first, void* second, void* third) const = 0;
	// The derivatives of y by a coordinate, from those of z. z2 and y2 are the second ones and may be null
	virtual void derive(std::size_t n, const void* first, const void* second, const void* z1, const void* z2, void* y1, void* y2) const = 0;
	// Back through these two. d: derivatives of the loss by y on entry and by z on return, d1 and d2 the same for y1 and y2
	virtual void back(std::size_t n, const void* first, void* d) const = 0;
	virtual void back_derived(std::size_t n, const void* first, const void* second, const void* third, const void* z1, const void* z2, void* d, void* d1, void* d2) const = 0;

	struct Adam { double rate, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8; };
	// Step t >= 1. powers: beta1^(t-1) and beta2^(t-1) in this format on entry, computed step by step as in PositNN
	virtual void adam(const Adam&, double (&powers)[2], std::size_t n, const void* gradient, void* mean, void* square, void* weight) const = 0;

protected:
	Numbers(std::string name, std::size_t bytes) : name(std::move(name)), bytes(bytes) {}
};

// Throws std::invalid_argument if this program does not have the format
const Numbers& numbers(const std::string& name);
std::vector<std::string> names_of_numbers();
std::unique_ptr<Numbers> make_float_numbers(const std::string& name);    // null: no such format

class Array {
public:
	Array() = default;
	Array(const Numbers& type, std::size_t size) : type_(&type), size_(size), memory((size * type.bytes + 7) / 8 + 8) {}
	const Numbers& type() const { return *type_; }
	std::size_t size() const { return size_; }
	std::size_t bytes() const { return size_ * type_->bytes; }
	void* at(std::size_t i = 0) { return reinterpret_cast<unsigned char*>(memory.data()) + i * type_->bytes; }
	const void* at(std::size_t i = 0) const { return reinterpret_cast<const unsigned char*>(memory.data()) + i * type_->bytes; }
	bool empty() const { return size_ == 0; }

	void resize(const Numbers& type, std::size_t size) { if (type_ != &type || size_ != size) *this = Array(type, size); }
	void assign(const std::vector<double>& x) { type_->from_doubles(size_, x.data(), at()); }
	std::vector<double> values(std::size_t first, std::size_t n) const { std::vector<double> x(n); type_->to_doubles(n, at(first), x.data()); return x; }
	std::vector<double> values() const { return values(0, size_); }
	std::uint64_t digest() const {
		std::uint64_t h = 14695981039346656037ull;
		const auto* p = static_cast<const unsigned char*>(at());
		for (std::size_t i = 0; i < bytes(); ++i) h = (h ^ p[i]) * 1099511628211ull;
		return h;
	}

private:
	const Numbers* type_ = nullptr;
	std::size_t size_ = 0;
	std::vector<std::uint64_t> memory;                   // zeros, which are 0 in every format
};

void convert(std::size_t n, const Numbers& from, const void* x, const Numbers& to, void* y);
// x in another format: x itself if it has that format, otherwise space
const Array& as(const Array& x, const Numbers& type, Array& space);
