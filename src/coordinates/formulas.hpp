#pragma once
// formulas.hpp: everything of numbers.hpp but the products, for one type of numbers. transform() of the posit library calls
// a formula with several posits at a time, and the one here with single floats: all operations in a formula are rounded
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch.hpp>
#include <positnn/utils/parallel.hpp>
#include "numbers.hpp"

namespace formulas {

namespace batch = sw::universal::posit_batch;
template<class T> struct is_posit : std::false_type {};
template<unsigned n, unsigned es, class bt> struct is_posit<sw::universal::posit<n, es, bt>> : std::true_type {};

// Floats. Without these, sqrt() of a float would be the one of C, which makes a double of it. Whether a product and a sum are rounded once or twice is up to the compiler, as everywhere with floats
template<class T> requires std::is_floating_point_v<T> inline T fma(T a, T b, T c) { return a * b + c; }
template<class T> requires std::is_floating_point_v<T> inline T fmma(T a, T b, T c, T d) { return a * b + c * d; }
template<class T> requires std::is_floating_point_v<T> inline T sqrt(T a) { return std::sqrt(a); }
// The nearest float, as the functions of posits give the nearest posit
template<class T> requires std::is_floating_point_v<T> inline T sin(T a) { return T(std::sin(double(a))); }
template<class T> requires std::is_floating_point_v<T> inline T cos(T a) { return T(std::cos(double(a))); }
template<class T> requires std::is_floating_point_v<T> inline T tanh(T a) { return T(std::tanh(double(a))); }

template<class T, class F, class Results, class... More>
void transform(std::size_t n, F f, const Results& results, const T* x, const More*... more) {
	if constexpr (is_posit<T>::value) batch::transform(n, f, results, x, more...);
	else if constexpr (std::is_pointer_v<Results>) for (std::size_t i = 0; i < n; ++i) results[i] = f(x[i], more[i]...);
	else for (std::size_t i = 0; i < n; ++i) std::apply([&](auto*... r) { std::tie(r[i]...) = f(x[i], more[i]...); }, results);
}
template<class T> void sine(std::size_t n, const T* x, T* y) { if constexpr (is_posit<T>::value) batch::sin(n, x, y); else for (std::size_t i = 0; i < n; ++i) y[i] = sin(x[i]); }
template<class T> void cosine(std::size_t n, const T* x, T* y) { if constexpr (is_posit<T>::value) batch::cos(n, x, y); else for (std::size_t i = 0; i < n; ++i) y[i] = cos(x[i]); }
template<class T> void tangent(std::size_t n, const T* x, T* y) { if constexpr (is_posit<T>::value) batch::tanh(n, x, y); else for (std::size_t i = 0; i < n; ++i) y[i] = tanh(x[i]); }

// Parts that threads share
template<class F> void parts(std::size_t n, F f) { parallel_blocks(n, 2048, 64, [&](std::size_t begin, std::size_t end) { f(begin, end - begin); }); }

template<class T>
class With : public Numbers {
public:
	explicit With(std::string name) : Numbers(std::move(name), sizeof(T)) {}

	void from_doubles(std::size_t n, const double* x, void* y) const override {
		if constexpr (is_posit<T>::value) batch::convert(n, x, to(y)); else for (std::size_t i = 0; i < n; ++i) to(y)[i] = T(x[i]);
	}
	void to_doubles(std::size_t n, const void* x, double* y) const override {
		if constexpr (is_posit<T>::value) batch::convert(n, of(x), y); else for (std::size_t i = 0; i < n; ++i) y[i] = double(of(x)[i]);
	}
	double largest(std::size_t n, const void* x) const override {
		double most = 0;
		for (std::size_t i = 0; i < n; ++i) { const double v = std::fabs(double(of(x)[i])); if (!(v <= most)) most = v; }
		return most;
	}
	void combine(std::size_t n, const void* x, double alpha, const void* y, double beta, void* z) const override {
		const T a(alpha), b(beta);
		if (beta == 1) parts(n, [&](std::size_t i, std::size_t m) { transform(m, [=](const auto& p, const auto& q) { return fma(p, a, q); }, to(z) + i, of(x) + i, of(y) + i); });
		else parts(n, [&](std::size_t i, std::size_t m) { transform(m, [=](const auto& p, const auto& q) { return fmma(p, a, q, b); }, to(z) + i, of(x) + i, of(y) + i); });
	}
	void scale(std::size_t n, const void* x, double alpha, void* z) const override {
		const T a(alpha);
		parts(n, [&](std::size_t i, std::size_t m) { transform(m, [=](const auto& p) { return p * a; }, to(z) + i, of(x) + i); });
	}
	void divide(std::size_t n, const void* x, double by, void* z) const override {
		const T b(by);
		parts(n, [&](std::size_t i, std::size_t m) { transform(m, [=](const auto& p) { return p / b; }, to(z) + i, of(x) + i); });
	}

	void activate(Activation f, double omega, std::size_t n, const void* z, void* y, void* first, void* second, void* third) const override {
		const T w(omega), minus_square(-omega * omega), one(1), minus_two(-2), six(6);
		parts(n, [&](std::size_t i, std::size_t m) {
			const T* const x = of(z) + i; T* const r = to(y) + i; T* const d1 = to(first) + i; T* const d2 = second ? to(second) + i : nullptr; T* const d3 = third ? to(third) + i : nullptr;
			if (f == Activation::sine) {
				std::vector<T> angle(m);
				transform(m, [=](const auto& a) { return a * w; }, angle.data(), x);
				sine(m, angle.data(), r);
				cosine(m, angle.data(), d1);
				transform(m, [=](const auto& c) { return c * w; }, d1, d1);
				if (d2) transform(m, [=](const auto& s) { return s * minus_square; }, d2, r);
				if (d3) transform(m, [=](const auto& c) { return c * minus_square; }, d3, d1);
			}
			else {
				tangent(m, x, r);
				transform(m, [=](const auto& t) { return fma(t, -t, one); }, d1, r);
				if (d2) transform(m, [=](const auto& t, const auto& d) { return t * d * minus_two; }, d2, r, d1);
				if (d3) transform(m, [=](const auto& t, const auto& d) { return fma(t * t, six, minus_two) * d; }, d3, r, d1);
			}
		});
	}
	void derive(std::size_t n, const void* first, const void* second, const void* z1, const void* z2, void* y1, void* y2) const override {
		parts(n, [&](std::size_t i, std::size_t m) {
			if (y2) transform(m, [](const auto& f1, const auto& f2, const auto& a, const auto& b) { return fmma(f1, b, f2 * a, a); }, to(y2) + i, of(first) + i, of(second) + i, of(z1) + i, of(z2) + i);
			transform(m, [](const auto& f1, const auto& a) { return f1 * a; }, to(y1) + i, of(first) + i, of(z1) + i);
		});
	}
	void back(std::size_t n, const void* first, void* d) const override {
		parts(n, [&](std::size_t i, std::size_t m) { transform(m, [](const auto& f1, const auto& e) { return f1 * e; }, to(d) + i, of(first) + i, of(d) + i); });
	}
	void back_derived(std::size_t n, const void* first, const void* second, const void* third, const void* z1, const void* z2, void* d, void* d1, void* d2) const override {
		const T two(2);
		// d already holds what belongs to y itself
		parts(n, [&](std::size_t i, std::size_t m) {
			if (!d2) {
				transform(m, [](const auto& f1, const auto& f2, const auto& a, const auto& e, const auto& e1) { return std::tuple(fma(f2 * a, e1, e), f1 * e1); },
					std::tuple(to(d) + i, to(d1) + i), of(first) + i, of(second) + i, of(z1) + i, of(d) + i, of(d1) + i);
				return;
			}
			transform(m, [](const auto& f2, const auto& f3, const auto& a, const auto& b, const auto& e, const auto& e1, const auto& e2) {
				return fma(f2 * a, e1, fma(fmma(f3 * a, a, f2, b), e2, e));
			}, to(d) + i, of(second) + i, of(third) + i, of(z1) + i, of(z2) + i, of(d) + i, of(d1) + i, of(d2) + i);
			transform(m, [=](const auto& f1, const auto& f2, const auto& a, const auto& e1, const auto& e2) { return std::tuple(fmma(f1, e1, f2 * a * two, e2), f1 * e2); },
				std::tuple(to(d1) + i, to(d2) + i), of(first) + i, of(second) + i, of(z1) + i, of(d1) + i, of(d2) + i);
		});
	}

	void adam(const Adam& o, double (&powers)[2], std::size_t n, const void* gradient, void* mean, void* square, void* weight) const override {
		const T b1(o.beta1), b2(o.beta2), one(1), rest1 = one - b1, rest2 = one - b2, rate(o.rate), epsilon(o.epsilon);
		if (double(rest1) == 0 || double(rest2) == 0 || double(rate) == 0 || double(epsilon) == 0) throw std::invalid_argument("Adam does not work in " + name + ": one of its constants becomes 0. Give the optimizer a wider format");
		const T p1 = T(powers[0]) * b1, p2 = T(powers[1]) * b2, correct1 = one / (one - p1), correct2 = one / (one - p2);
		powers[0] = double(p1); powers[1] = double(p2);
		parts(n, [&](std::size_t i, std::size_t m) {
			transform(m, [=](const auto& g, const auto& a, const auto& s, const auto& w) {
				const auto new_mean = fmma(a, b1, g, rest1);
				const auto new_square = fmma(s, b2, g * g, rest2);
				return std::tuple(w - new_mean * correct1 * rate / (sqrt(new_square * correct2) + epsilon), new_mean, new_square);
			}, std::tuple(to(weight) + i, to(mean) + i, to(square) + i), of(gradient) + i, of(mean) + i, of(square) + i, of(weight) + i);
		});
	}

protected:
	static const T* of(const void* x) { return static_cast<const T*>(x); }
	static T* to(void* x) { return static_cast<T*>(x); }
};

} // namespace formulas
