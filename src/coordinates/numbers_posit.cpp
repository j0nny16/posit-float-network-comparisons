// numbers_posit.cpp: numbers.hpp for one posit. Compiled once for every format, with BITS, ES and MAKE
#include <positnn/tensor/products.hpp>
#include "formulas.hpp"

namespace {
using Posit = sw::universal::posit<BITS, ES>;
class Posits final : public formulas::With<Posit> {
public:
	Posits() : With("posit" + std::to_string(BITS) + "_" + std::to_string(ES)) {}
	void product(const Product& p, const void* a, const void* b, const void* addend, void* c) const override {
		vectorized::matmul<BITS, ES>(p.rows, p.columns, p.terms, of(a), p.a_row, p.a_column, of(b), p.b_row, p.b_column, of(addend), to(c));
	}
	void column_sums(std::size_t rows, std::size_t columns, const void* x, void* sums) const override {
		for (std::size_t j = 0; j < columns; ++j) to(sums)[j] = formulas::batch::fused_sum(rows, of(x) + j, columns);
	}
	double dot(std::size_t n, const void* x, const void* y) const override { return double(formulas::batch::fdp(n, of(x), of(y))); }
};
}
std::unique_ptr<Numbers> MAKE() { return std::make_unique<Posits>(); }
