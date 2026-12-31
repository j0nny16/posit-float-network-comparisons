// coordinates.cpp: checks src/coordinates
//   - loss and gradients in float64 against those that LibTorch finds by automatic differentiation, for all problems
//   - L-BFGS and Adam against those of LibTorch, step by step
//   - the network in posits against loops over single posits with a quire, bit for bit
//   - every format: the same bits for any number of threads, and gradients as close to float64 as its width allows
#ifdef WITH_LIBTORCH
#include <torch/torch.h>
#endif
#include <cstdio>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/mathlib.hpp>
#include <positnn/utils/parallel.hpp>
#include <positnn/utils/Quire.hpp>
#include "coordinates/lbfgs.hpp"
#include "coordinates/problems.hpp"

static int failed = 0;
static void check(bool good, const std::string& what) { std::printf("%s  %s\n", good ? "ok    " : "FAILED", what.c_str()); std::fflush(stdout); failed += !good; }
static double distance(const std::vector<double>& a, const std::vector<double>& b) {
	double d = 0, n = 0;
	for (std::size_t i = 0; i < a.size(); ++i) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
	return std::sqrt(d / n);
}
struct Case { const char* problem; Shape shape; };
static std::vector<Case> cases() {
	Shape tanh, sine;
	tanh.width = 13; tanh.hidden = 3;
	sine.width = 13; sine.hidden = 2; sine.activation = Activation::sine; sine.omega = sine.first_omega = 3;
	return { { "image", sine }, { "image", tanh }, { "heat", tanh }, { "heat", sine }, { "plate", tanh }, { "plate", sine }, { "convection", tanh }, { "convection", sine },
		{ "burgers", tanh }, { "burgers", sine }, { "helmholtz", tanh }, { "helmholtz", sine }, { "reaction", tanh }, { "reaction", sine } };
}
static ProblemOptions options(const char* name) { ProblemOptions o; o.name = name; o.points = 9; o.coefficient = std::string(name) == "heat" ? 0.3 : 2; o.border = 1.7; return o; }

#ifdef WITH_LIBTORCH
using torch::Tensor;
// The same loss written down as an equation
struct Reference {
	const Problem& p;
	const Shape shape;
	Tensor parameters;                                   // one after the other, as in Network
	Tensor net(const Tensor& x) const {
		Tensor y = x;
		std::int64_t at = 0, in = 2;
		for (std::size_t l = 0; l <= shape.hidden; ++l) {
			const std::int64_t out = l < shape.hidden ? std::int64_t(shape.width) : 1;
			y = y.matmul(parameters.slice(0, at, at + in * out).view({ out, in }).t()) + parameters.slice(0, at + in * out, at + in * out + out);
			at += (in + 1) * out;
			in = out;
			if (l < shape.hidden) y = shape.activation == Activation::sine ? torch::sin(shape.omega * y) : torch::tanh(y);
		}
		return y;
	}
	static Tensor by(const Tensor& y, const Tensor& x) { return torch::autograd::grad({ y }, { x }, { torch::ones_like(y) }, true, true)[0]; }
	Tensor loss() const {
		const auto points = torch::tensor(std::vector<double>(p.input.begin(), p.input.begin() + std::ptrdiff_t(2 * p.rows.points)), torch::kFloat64).view({ -1, 2 });
		Tensor sum = torch::zeros({}, torch::kFloat64);
		if (p.rows.inner) {
			Tensor a = points.slice(0, 0, std::int64_t(p.rows.inner)).select(1, 0).clone().set_requires_grad(true), b = points.slice(0, 0, std::int64_t(p.rows.inner)).select(1, 1).clone().set_requires_grad(true);
			const Tensor u = net(torch::stack({ a, b }, 1)).squeeze(1), ua = by(u, a), ub = by(u, b);
			const Tensor r = p.name == "heat" ? ub - 0.3 * by(ua, a) : p.name == "plate" ? by(ua, a) + by(ub, b) : p.name == "convection" ? ub + 2 * ua
				: p.name == "burgers" ? ub + u * ua - 2 * by(ua, a) : p.name == "reaction" ? ub - 2 * u * (1 - u)
				: by(ua, a) + by(ub, b) + u - (1 - 5 * M_PI * M_PI) * torch::sin(M_PI * a.detach()) * torch::sin(2 * M_PI * b.detach());
			sum = sum + r.square().mean();
		}
		const Tensor u = net(points).squeeze(1);
		const double border = p.rows.inner ? p.border : 1;
		for (const auto& k : p.known) sum = sum + border * (u.slice(0, std::int64_t(k.first), std::int64_t(k.first + k.target.size())) - torch::tensor(k.target, torch::kFloat64)).square().mean();
		const std::int64_t c = std::int64_t(p.circle), n = std::int64_t(p.edge);
		if (c) sum = sum + border * (u.slice(0, c, c + n) - u.slice(0, c + n, c + 2 * n)).square().mean();
		return sum;
	}
};
static void against_libtorch() {
	torch::set_num_threads(2);
	for (const Case& c : cases()) {
		Problem p(options(c.problem));
		const Roles r = Roles::parse("float64");
		Network net(r, c.shape);
		Array w(*r.optimizer, net.size()), g;
		w.assign(net.start(5));
		const double loss = p.loss(net, w, g);
		Reference reference{ p, c.shape, torch::tensor(w.values(), torch::kFloat64).set_requires_grad(true) };
		const Tensor wanted = reference.loss();
		wanted.backward();
		const Tensor gradient = reference.parameters.grad();
		const double d = distance(g.values(), std::vector<double>(gradient.data_ptr<double>(), gradient.data_ptr<double>() + gradient.numel()));
		const std::string name = std::string(c.problem) + (c.shape.activation == Activation::sine ? ", sine" : ", tanh");
		char text[200];
		std::snprintf(text, sizeof text, "%-18s loss %.6g and gradients of LibTorch: relative differences %.1e, %.1e", name.c_str(), loss, std::fabs(loss / wanted.item<double>() - 1), d);
		check(std::fabs(loss / wanted.item<double>() - 1) < 1e-12 && d < 1e-11, text);

		if (c.shape.activation == Activation::sine && !p.is_picture()) continue;
		Reference moving{ p, c.shape, torch::tensor(w.values(), torch::kFloat64).set_requires_grad(true) };
		constexpr int steps = 25;
		torch::optim::LBFGS theirs({ moving.parameters }, torch::optim::LBFGSOptions(1).max_iter(1).max_eval(100).history_size(7).tolerance_grad(0).tolerance_change(0).line_search_fn("strong_wolfe"));
		Lbfgs ours(*r.optimizer, net.size(), 7);
		double most = 0;
		for (int i = 0; i < steps; ++i) {
			theirs.step([&] { theirs.zero_grad(); Tensor l = moving.loss(); l.backward(); return l; });
			ours.step(w, [&](const Array& x, Array& y) { return p.loss(net, x, y); });
			const double l = moving.loss().item<double>();
			most = std::max(most, std::fabs(ours.loss / l - 1));
		}
		std::snprintf(text, sizeof text, "%-18s %d steps of L-BFGS as LibTorch: loss %.6g, largest relative difference %.1e", name.c_str(), steps, ours.loss, most);
		check(most < 1e-6, text);
	}
	// Adam with gradients of all sizes. In float32 the two round in another order
	for (const std::string name : { "float64", "float32" }) {
		const bool wide = name == "float64";
		const auto kind = wide ? torch::kFloat64 : torch::kFloat32;
		const Numbers& O = *Roles::parse(name).optimizer;
		constexpr std::size_t n = 5000;
		std::vector<double> w(n), g(n);
		for (std::size_t i = 0; i < n; ++i) w[i] = std::sin(double(i));
		Array weight(O, n), mean(O, n), square(O, n), gradient(O, n);
		weight.assign(w);
		Tensor theirs = torch::tensor(w, torch::kFloat64).to(kind).set_requires_grad(true);
		torch::optim::Adam adam({ theirs }, torch::optim::AdamOptions(0.003));
		double powers[2] = { 1, 1 };
		for (int t = 0; t < 50; ++t) {
			for (std::size_t i = 0; i < n; ++i) g[i] = std::cos(double(i * std::size_t(t + 1))) * std::exp2(-double(i % 30));
			gradient.assign(g);
			O.adam({ 0.003 }, powers, n, gradient.at(), mean.at(), square.at(), weight.at());
			theirs.mutable_grad() = torch::tensor(g, torch::kFloat64).to(kind);
			adam.step();
		}
		const Tensor t = theirs.detach().to(torch::kFloat64);
		const double d = distance(weight.values(), std::vector<double>(t.data_ptr<double>(), t.data_ptr<double>() + n));
		char text[120];
		std::snprintf(text, sizeof text, "50 steps of Adam as LibTorch in %s: relative difference %.1e", name.c_str(), d);
		check(d < (wide ? 1e-13 : 3e-6) && (wide || d > 1e-9), text);
	}
}
#endif

// The network with one posit at a time
template<class T>
struct Naive {
	const Shape s;
	const Rows r;
	using Matrix = std::vector<T>;
	static constexpr unsigned n = T::nbits, e = T::es;
	static T sum_of_products(std::size_t terms, const T* a, std::size_t da, const T* b, std::size_t db, const T* addend) {
		Quire<n, e> q;
		q.clear();
		for (std::size_t k = 0; k < terms; ++k) q += Quire_mul(a[k * da], b[k * db]);
		if (addend) q += *addend;
		return to_posit(q);
	}
	std::vector<Matrix> x, z, f1, f2, f3;
	std::vector<std::size_t> in, out, at;
	Matrix forward(const Matrix& w, Matrix input) {
		std::size_t from = 2, place = 0;
		for (std::size_t l = 0; l <= s.hidden; ++l) {
			const std::size_t to = l < s.hidden ? s.width : 1, rows = r.count(), m = r.points * to, inner = r.inner * to;
			in.push_back(from); out.push_back(to); at.push_back(place);
			Matrix a(rows * to);
			for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < to; ++j)
				a[i * to + j] = sum_of_products(from, &input[i * from], 1, &w[place + j * from], 1, i < r.points ? &w[place + from * to + j] : nullptr);
			x.push_back(input); z.push_back(a);
			if (l == s.hidden) return a;
			Matrix y(a.size()), d1(m), d2(m), d3(m);
			for (std::size_t i = 0; i < m; ++i) {
				if (s.activation == Activation::sine) {
					const T omega(s.omega), square(-s.omega * s.omega), angle = a[i] * omega;
					y[i] = sin(angle); d1[i] = cos(angle) * omega; d2[i] = y[i] * square; d3[i] = d1[i] * square;
				}
				else { y[i] = tanh(a[i]); d1[i] = fma(y[i], -y[i], T(1)); d2[i] = y[i] * d1[i] * T(-2); d3[i] = fma(y[i] * y[i], T(6), T(-2)) * d1[i]; }
			}
			for (int c = 0; c < 2; ++c) if (r.order[std::size_t(c)]) for (std::size_t i = 0; i < inner; ++i) {
				const std::size_t one = r.first(c, 1) * to + i;
				y[one] = d1[i] * a[one];
				if (r.order[std::size_t(c)] == 2) y[one + inner] = fmma(d1[i], a[one + inner], d2[i] * a[one], a[one]);
			}
			f1.push_back(d1); f2.push_back(d2); f3.push_back(d3);
			input = y;
			place += (from + 1) * to;
			from = to;
		}
		return {};
	}
	Matrix backward(const Matrix& w, Matrix d, T by) {
		Matrix g(w.size());
		const Matrix ones(r.points, T(1));
		for (std::size_t l = s.hidden + 1; l-- > 0;) {
			for (std::size_t j = 0; j < out[l]; ++j) {
				for (std::size_t k = 0; k < in[l]; ++k) g[at[l] + j * in[l] + k] = sum_of_products(r.count(), &d[j], out[l], &x[l][k], in[l], nullptr) / by;
				g[at[l] + in[l] * out[l] + j] = sum_of_products(r.points, &d[j], out[l], ones.data(), 1, nullptr) / by;
			}
			if (l == 0) break;
			const std::size_t m = in[l], inner = r.inner * m;
			Matrix b(r.count() * m);
			for (std::size_t i = 0; i < r.count(); ++i) for (std::size_t k = 0; k < m; ++k) b[i * m + k] = sum_of_products(out[l], &d[i * out[l]], 1, &w[at[l] + k], m, nullptr);
			for (std::size_t i = 0; i < r.points * m; ++i) b[i] = f1[l - 1][i] * b[i];
			for (int c = 0; c < 2; ++c) if (r.order[std::size_t(c)]) for (std::size_t i = 0; i < inner; ++i) {
				const std::size_t one = r.first(c, 1) * m + i, two = one + inner;
				const T a = z[l - 1][one], d1 = f1[l - 1][i], d2 = f2[l - 1][i], d3 = f3[l - 1][i];
				if (r.order[std::size_t(c)] == 1) { b[i] = fma(d2 * a, b[one], b[i]); b[one] = d1 * b[one]; continue; }
				b[i] = fma(d2 * a, b[one], fma(fmma(d3 * a, a, d2, z[l - 1][two]), b[two], b[i]));
				b[one] = fmma(d1, b[one], d2 * a * T(2), b[two]);
				b[two] = d1 * b[two];
			}
			d = b;
		}
		return g;
	}
};
template<class T> static void against_single_posits(const std::string& name) {
	std::size_t differ = 0, all = 0;
	for (const Case& c : cases()) {
		Problem p(options(c.problem));
		const Roles r = Roles::parse(name + "-" + name + "-" + name + "-" + name);
		Network net(r, c.shape);
		Array w(*r.optimizer, net.size()), x(net.input_format(), p.input.size()), delta(*r.backward, p.rows.count()), g;
		w.assign(net.start(5)); x.assign(p.input);
		const auto single = [](const Array& a) { std::vector<T> v; for (const double d : a.values()) v.emplace_back(d); return v; };
		Naive<T> naive{ c.shape, p.rows, {}, {}, {}, {}, {}, {}, {}, {} };
		const auto same = [&](const std::vector<double>& a, const std::vector<T>& b) { for (std::size_t i = 0; i < b.size(); ++i) { ++all; differ += a[i] != double(b[i]); } };
		same(net.forward(p.rows, x, w).values(), naive.forward(single(w), single(x)));
		std::vector<double> d(p.rows.count());
		for (std::size_t i = 0; i < d.size(); ++i) d[i] = std::sin(1.7 * double(i) + 0.3) * std::exp2(double(i % 5) - 3);
		delta.assign(d);
		net.backward(delta, w, 81, g);
		same(g.values(), naive.backward(single(w), single(delta), T(81)));
	}
	check(differ == 0, name + ": " + std::to_string(all) + " outputs and gradients as with single posits and a quire, " + std::to_string(differ) + " differ");
}

// Wide ends: with the format of the optimizer everywhere nothing changes, otherwise the gradients come closer to the right ones
static void wide_ends() {
	const auto gradient = [](const std::string& roles, bool wide, const std::vector<double>& start) {
		Shape shape;
		shape.wide_ends = wide;
		Problem p(options("heat"));
		Network net(Roles::parse(roles), shape);
		Array w(*net.roles.optimizer, net.size()), g;
		w.assign(start.empty() ? net.start(5) : start);
		p.loss(net, w, g);
		return g.values();
	};
	const std::vector<double> right = gradient("float64", false, {});
	check(gradient("posit16_1", true, {}) == gradient("posit16_1", false, {}), "wide ends change nothing when all roles have one format");
	const double narrow = distance(gradient("posit8_1", false, {}), right), wide = distance(gradient("posit8_1", true, {}), right);
	char text[120];
	std::snprintf(text, sizeof text, "wide ends of posit8_1: gradients differ from float64 by %.1e instead of %.1e", wide, narrow);
	check(wide < narrow, text);
}

// The scale changes no bit with floats, and helps narrow posits
static void scales() {
	const auto gradient = [](const std::string& roles, double scale, const char* problem) {
		Shape shape;
		shape.activation = Activation::sine;
		shape.omega = shape.first_omega = 30;
		shape.scale = scale;
		Problem p(options(problem));
		Network net(Roles::parse(roles), shape);
		Array w(*net.roles.optimizer, net.size()), g;
		w.assign(net.start(5));
		p.loss(net, w, g);
		return g.values();
	};
	for (const char* const problem : { "image", "heat" }) for (const char* const roles : { "float64", "float32", "bfloat16" })
		check(gradient(roles, 1, problem) == gradient(roles, 32, problem), std::string("scale 32 changes no gradient of ") + problem + " in " + roles);
	const std::vector<double> right = gradient("float64", 1, "image");
	const double without = distance(gradient("posit12_1", 1, "image"), right), with = distance(gradient("posit12_1", 32, "image"), right);
	char text[120];
	std::snprintf(text, sizeof text, "scale 32 of posit12_1: gradients differ from float64 by %.1e instead of %.1e", with, without);
	check(with < without, text);
}

static void every_format() {
	std::vector<std::string> names = { "float32", "float32e", "float16", "bfloat16", "emu_mxfp8", "emu_nvfp4", "posit16_1-posit12_1-posit14_2-posit32_2", "posit8_1-float32-emu_mxfp8-float64" };
	for (const std::string& n : names_of_numbers()) if (n.starts_with("posit")) names.push_back(n);
	Shape shape;
	Problem exact(options("heat"));
	const Roles d = Roles::parse("float64");
	Network best(d, shape);
	Array w(*d.optimizer, best.size()), wanted;
	w.assign(best.start(5));
	exact.loss(best, w, wanted);
	for (const std::string& n : names) {
		const Roles r = Roles::parse(n);
		std::uint64_t digest[3];
		std::vector<double> g;
		const std::size_t threads[3] = { 1, 2, 4 };
		for (int i = 0; i < 3; ++i) {
			set_parallel_threads(threads[i]);
			Problem p(options("heat"));
			Network net(r, shape);
			Array v(*r.optimizer, net.size()), a;
			v.assign(w.values());
			Lbfgs steps(*r.optimizer, net.size());
			p.loss(net, v, a);
			g = a.values();
			for (int k = 0; k < 3; ++k) steps.step(v, [&](const Array& x, Array& y) { return p.loss(net, x, y); });
			digest[i] = v.digest();
		}
		char text[200];
		const double off = distance(g, wanted.values());
		std::snprintf(text, sizeof text, "%-44s the same with 1, 2 and 4 threads. Gradients differ from float64 by %.1e", n.c_str(), off);
		const bool wide = n == "float32" || n == "float32e" || n == "posit32_2";
		check(digest[0] == digest[1] && digest[1] == digest[2] && off < (wide ? 1e-5 : 1.5), text);
	}
}

int main() {
#ifdef WITH_LIBTORCH
	against_libtorch();
#else
	std::printf("LibTorch is not there: no comparison with it\n");
#endif
	against_single_posits<sw::universal::posit<8, 2>>("posit8_2");
	against_single_posits<sw::universal::posit<12, 1>>("posit12_1");
	against_single_posits<sw::universal::posit<16, 1>>("posit16_1");
	against_single_posits<sw::universal::posit<32, 2>>("posit32_2");
	wide_ends();
	scales();
	every_format();
	std::printf(failed ? "%d FAILED\n" : "all good\n", failed);
	return failed != 0;
}
