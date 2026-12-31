#pragma once
// problems.hpp: what the networks learn
//
//   image        the brightness at (x, y) of a picture, in [-1, 1]                         (Sitzmann et al. 2020)
//   heat         u_t = a u_xx on a rod, 0 at both ends, sin(pi x) at the start              u = exp(-a pi^2 t) sin(pi x)
//   plate        u_xx + u_yy = 0 on a square, sin(pi x) at one edge, 0 at the others         u = sin(pi x) sinh(pi (1 - y)) / sinh(pi)
//   convection   u_t + b u_x = 0 on a circle, sin(x) at the start                           u = sin(x - b t)
//   burgers      u_t + u u_x - a u_xx = 0 on [-1, 1], 0 at both ends, -sin(pi x) at the start (Raissi et al. 2017); a = 0.01 / pi
//                makes a steep front in the middle. The solution is the integral of Cole and Hopf
//   helmholtz    u_xx + u_yy + u = q on [-1, 1]^2, 0 at the edges                          u = sin(pi x) sin(a pi y) (Wang et al. 2021)
//   reaction     u_t = a u (1 - u) on a circle, a bell h(x) at the start                   u = h / (h + (1 - h) exp(-a t)) (Krishnapriyan et al. 2021)
//
// All but the picture learn from the equation, the start and the edges only (Raissi et al. 2017), and are compared with the
// solution. Their loss is the mean square of the residual at the points of a grid plus those of the errors at each border
#include <cmath>
#include <fstream>
#include <functional>
#include <numbers>
#include "network.hpp"

struct Picture { std::size_t edge = 0; std::vector<double> grey; };     // in [-1, 1]

// A test picture that needs no file: smooth shapes, sharp edges and a fine pattern, at any resolution
inline double test_picture(double x, double y) {
	const auto edge = [](double d) { return 0.5 + 0.5 * std::tanh(120 * d); };
	double v = 0.25 * x - 0.35 * y;
	v += 0.75 * edge(0.33 - std::hypot(x + 0.42, y + 0.38)) * (0.6 + 0.4 * x);
	v -= 0.9 * edge(0.27 - std::max(std::fabs(x - 0.45), std::fabs(y + 0.45)));
	v += 0.5 * edge(0.36 - std::hypot(x - 0.45, y - 0.42)) * std::sin(45 * std::hypot(x - 0.45, y - 0.42));
	v += 0.45 * edge(0.3 - std::max(std::fabs(x + 0.45), std::fabs(y - 0.45))) * std::sin(28 * (x + y)) * std::cos(17 * (x - y));
	return std::clamp(v, -1.0, 1.0);
}
// A square cut from the middle of a binary PGM file and averaged down
inline Picture read_picture(const std::string& name, std::size_t edge) {
	std::ifstream in(name, std::ios::binary);
	std::string kind;
	std::size_t w = 0, h = 0, most = 0;
	in >> kind >> w >> h >> most;
	in.get();
	std::vector<unsigned char> p(w * h);
	in.read(reinterpret_cast<char*>(p.data()), std::streamsize(p.size()));
	const std::size_t part = std::min(w, h) / edge;
	if (!in || kind != "P5" || most != 255 || part == 0) throw std::invalid_argument(name + " is no binary PGM of 8 bits with at least " + std::to_string(edge) + " pixels per side and no comments");
	const std::size_t left = (w - part * edge) / 2, top = (h - part * edge) / 2;
	Picture r{ edge, std::vector<double>(edge * edge) };
	for (std::size_t y = 0; y < edge; ++y) for (std::size_t x = 0; x < edge; ++x) {
		double sum = 0;
		for (std::size_t i = 0; i < part; ++i) for (std::size_t j = 0; j < part; ++j) sum += p[(top + y * part + i) * w + left + x * part + j];
		r.grey[y * edge + x] = sum / double(part * part) / 127.5 - 1;
	}
	return r;
}

// The solution of the equation of Burgers that begins with -sin(pi x): a quotient of two integrals over y, the largest factor taken out
inline double burgers_solution(double x, double t, double a) {
	const double pi = std::numbers::pi;
	if (t == 0) return -std::sin(pi * x);
	constexpr int steps = 20000;
	const auto power = [&](double y) { return -std::cos(pi * y) / (2 * pi * a) - (x - y) * (x - y) / (4 * a * t); };
	const double reach = std::min(3.0, 4 * std::sqrt(a * t) + 2.5 * t);
	double most = -1e300, above = 0, below = 0;
	const auto place = [&](int i) { return x - reach + 2 * reach * double(i) / steps; };
	for (int i = 0; i <= steps; ++i) most = std::max(most, power(place(i)));
	for (int i = 0; i <= steps; ++i) { const double f = std::exp(power(place(i)) - most); above -= std::sin(pi * place(i)) * f; below += f; }
	return above / below;
}

struct ProblemOptions {
	std::string name;
	std::size_t points = 0;                              // per side of the grid
	double coefficient = 0;                              // a or b of the equation, 0: the usual one
	double border = 1;                                   // weight of the errors at the borders in the loss
	std::string picture;                                 // a file, or empty
};

class Problem {
public:
	explicit Problem(const ProblemOptions& o) : name(o.name), edge(o.points), border(o.border) {
		const double pi = std::numbers::pi, last = double(edge - 1);
		if (edge < 3) throw std::invalid_argument("At least 3 points per side");
		std::vector<double> value_rows;
		const auto point = [&](double x, double y) { value_rows.push_back(x); value_rows.push_back(y); };
		const auto fixed = [&](auto place, auto target) {               // edge points with known values
			Fixed f{ value_rows.size() / 2, std::vector<double>(edge) };
			for (std::size_t i = 0; i < edge; ++i) { const auto [x, y] = place(double(i) / last); point(x, y); f.target[i] = target(double(i) / last); }
			known.push_back(f);
		};
		using Point = std::pair<double, double>;
		const auto zero = [](double) { return 0.0; };
		if (name == "image") {
			Picture p = o.picture.empty() ? Picture{ edge, {} } : read_picture(o.picture, edge);
			for (std::size_t y = 0; y < edge; ++y) for (std::size_t x = 0; x < edge; ++x) {
				const double a = 2 * double(x) / last - 1, b = 2 * double(y) / last - 1;
				point(a, b);
				if (o.picture.empty()) p.grey.push_back(test_picture(a, b));
			}
			known.push_back({ 0, p.grey });
			exact = p.grey;
			seen = value_rows;
		}
		else {
			double width = 1, left = 0, low = 0, height = 1, coefficient = o.coefficient;
			std::function<double(double, double)> solution;
			if (name == "heat") {
				const double a = coefficient = coefficient ? coefficient : 0.1;
				rows.order = { 2, 1 };
				terms = { { 0, 2, -a }, { 1, 1, 1 } };
				solution = [=](double x, double t) { return std::exp(-a * pi * pi * t) * std::sin(pi * x); };
			}
			else if (name == "plate") {
				rows.order = { 2, 2 };
				terms = { { 0, 2, 1 }, { 1, 2, 1 } };
				solution = [=](double x, double y) { return std::sin(pi * x) * std::sinh(pi * (1 - y)) / std::sinh(pi); };
			}
			else if (name == "convection") {
				const double b = coefficient = coefficient ? coefficient : 30;
				width = 2 * pi;
				rows.order = { 1, 1 };
				terms = { { 0, 1, b }, { 1, 1, 1 } };
				solution = [=](double x, double t) { return std::sin(x - b * t); };
			}
			else if (name == "burgers") {
				const double a = coefficient = coefficient ? coefficient : 0.01 / pi;
				left = -1; width = 2;
				rows.order = { 2, 1 };
				terms = { { 0, 2, -a }, { 1, 1, 1 } };
				extra = Extra::product;
				solution = [=](double x, double t) { return burgers_solution(x, t, a); };
			}
			else if (name == "helmholtz") {
				const double a = coefficient = coefficient ? coefficient : 4;
				left = low = -1; width = height = 2;
				rows.order = { 2, 2 };
				terms = { { 0, 2, 1 }, { 1, 2, 1 } };
				extra = Extra::source;
				solution = [=](double x, double y) { return std::sin(pi * x) * std::sin(a * pi * y); };
				for (std::size_t j = 0; j < edge; ++j) for (std::size_t i = 0; i < edge; ++i)
					source.push_back((1 - (1 + a * a) * pi * pi) * solution(left + width * double(i) / last, low + height * double(j) / last));
			}
			else if (name == "reaction") {
				const double a = coefficient = coefficient ? coefficient : 5;
				width = 2 * pi;
				rows.order = { 0, 1 };
				terms = { { 1, 1, 1 }, { 0, 0, -a } };
				extra = Extra::square;
				solution = [=](double x, double t) { const double h = std::exp(-8 * (x - pi) * (x - pi) / (pi * pi)); return h / (h + (1 - h) * std::exp(-a * t)); };
			}
			else throw std::invalid_argument("There is no problem " + name);
			rows.inner = edge * edge;
			for (std::size_t j = 0; j < edge; ++j) for (std::size_t i = 0; i < edge; ++i) point(left + width * double(i) / last, low + height * double(j) / last);
			fixed([&](double s) { return Point(left + width * s, low); }, [&](double s) { return name == "helmholtz" ? 0 : solution(left + width * s, low); });
			if (name == "convection" || name == "reaction") {
				circle = value_rows.size() / 2;
				for (const double x : { 0.0, width }) for (std::size_t i = 0; i < edge; ++i) point(x, double(i) / last);
			}
			else {
				fixed([&](double s) { return Point(left, low + height * s); }, zero);
				fixed([&](double s) { return Point(left + width, low + height * s); }, zero);
				if (name == "plate" || name == "helmholtz") fixed([&](double s) { return Point(left + width * s, low + height); }, zero);
			}
			// judged between the points it learns from
			for (std::size_t j = 0; j < edge; ++j) for (std::size_t i = 0; i < edge; ++i) {
				const double x = left + width * (double(i) + 0.5) / double(edge), t = low + height * (double(j) + 0.5) / double(edge);
				seen.push_back(x); seen.push_back(t);
				exact.push_back(solution(x, t));
			}
		}
		rows.points = value_rows.size() / 2;
		input = value_rows;
		input.resize(rows.count() * 2);
		for (int c = 0; c < 2; ++c) if (rows.order[std::size_t(c)])     // the coordinates by themselves: 1
			for (std::size_t i = 0; i < rows.inner; ++i) input[(rows.first(c, 1) + i) * 2 + std::size_t(c)] = 1;
		by = double(std::max(rows.inner, known[0].target.size()));
	}

	// The loss of a network and its gradient, both in the format of the optimizer
	double loss(Network& net, const Array& weight, Array& gradient) {
		const Numbers& O = *net.roles.optimizer;
		if (!ready) {
			points = Array(net.input_format(), input.size());
			points.assign(input);
			for (const Fixed& k : known) { targets.emplace_back(O, k.target.size()); targets.back().assign(k.target); }
			if (extra == Extra::source) { sources = Array(O, source.size()); sources.assign(source); }
			ready = true;
		}
		Array space, error(O, std::max(rows.inner, known[0].target.size())), delta(O, rows.count());
		const Array& out = as(net.forward(rows, points, weight), O, space);
		double sum = 0;
		const auto add = [&](std::size_t n, double part) {
			double x[2] = { O.dot(n, error.at(), error.at()), double(n) };
			sum = round(O, sum + round(O, round(O, x[0] / x[1]) * part));
		};
		if (rows.inner) {
			const auto row = [&](const Term& t) { return t.derivative ? rows.first(t.coordinate, t.derivative) : 0; };
			const std::size_t n = rows.inner, a = row(terms[0]), b = row(terms[1]);
			O.combine(n, out.at(a), terms[0].factor, out.at(b), terms[1].factor, error.at());
			// what the equations have beside their two linear terms. O.back() multiplies number by number
			const std::size_t slope = extra == Extra::product ? rows.first(0, 1) : 0;
			Array by_value, by_slope;                                    // the derivatives of these parts by u and by u_x
			if (extra == Extra::source) { O.combine(n, sources.at(), -1, error.at(), 1, error.at()); O.combine(n, out.at(), 1, error.at(), 1, error.at()); }
			else if (extra != Extra::none) {
				by_value = Array(O, n); by_slope = Array(O, n);
				O.scale(n, out.at(slope), 1, by_value.at());
				O.scale(n, out.at(), extra == Extra::product ? 1 : -terms[1].factor, by_slope.at());
				Array part(O, n);
				O.scale(n, by_slope.at(), 1, part.at());
				O.back(n, out.at(slope), part.at());
				O.combine(n, part.at(), 1, error.at(), 1, error.at());
			}
			add(n, 1);
			O.scale(n, error.at(), 2 * terms[0].factor * by / double(n), delta.at(a));
			O.scale(n, error.at(), 2 * terms[1].factor * by / double(n), delta.at(b));
			if (extra == Extra::source) O.scale(n, error.at(), 2 * by / double(n), delta.at());
			else if (extra == Extra::product) {
				O.scale(n, error.at(), 2 * by / double(n), delta.at()); O.scale(n, error.at(), 2 * by / double(n), delta.at(slope));
				O.back(n, by_value.at(), delta.at()); O.back(n, by_slope.at(), delta.at(slope));
			}
			else if (extra == Extra::square) {
				O.scale(n, error.at(), -4 * terms[1].factor * by / double(n), by_slope.at());
				O.back(n, by_value.at(), by_slope.at());
				O.combine(n, by_slope.at(), 1, delta.at(), 1, delta.at());
			}
		}
		const double part = rows.inner ? border : 1;
		for (std::size_t k = 0; k < known.size(); ++k) {
			const std::size_t n = known[k].target.size(), at = known[k].first;
			O.combine(n, targets[k].at(), -1, out.at(at), 1, error.at());
			add(n, part);
			O.scale(n, error.at(), 2 * part * by / double(n), delta.at(at));
		}
		if (circle) {
			O.combine(edge, out.at(circle + edge), -1, out.at(circle), 1, error.at());
			add(edge, part);
			O.scale(edge, error.at(), 2 * part * by / double(edge), delta.at(circle));
			O.scale(edge, error.at(), -2 * part * by / double(edge), delta.at(circle + edge));
		}
		net.backward(delta, weight, by, gradient);
		return sum;
	}

	// What the network makes of the places where it is judged, and how good that is: for a picture the ratio of signal and
	// noise in dB, for an equation the error relative to the solution, both of root mean squares
	double judge(Network& net, const Array& weight, std::vector<double>& seen_values) {
		Array places(net.input_format(), seen.size());
		places.assign(seen);
		Rows r;
		r.points = seen.size() / 2;
		seen_values = net.forward(r, places, weight, false).values();
		double error = 0, size = 0;
		for (std::size_t i = 0; i < exact.size(); ++i) {
			const double v = is_picture() ? std::clamp(seen_values[i], -1.0, 1.0) : seen_values[i];
			if (seen_values[i] != seen_values[i]) return NAN;
			error += (v - exact[i]) * (v - exact[i]);
			size += exact[i] * exact[i];
		}
		return is_picture() ? 10 * std::log10(4 * double(exact.size()) / error) : std::sqrt(error / size);
	}
	bool is_picture() const { return rows.inner == 0; }

	const std::string name;
	const std::size_t edge;
	std::vector<double> input, seen, exact;
	Rows rows;
	struct Term { int coordinate, derivative; double factor; };         // of the residual
	std::vector<Term> terms;
	enum class Extra { none, product, source, square } extra = Extra::none;   // u u_x, u - source, -factor u^2 with the factor of the second term
	std::vector<double> source;
	struct Fixed { std::size_t first; std::vector<double> target; };
	std::vector<Fixed> known;
	std::size_t circle = 0;                              // from here on `edge` points that have to equal the `edge` behind them. 0: none
	const double border;
	double by = 1;

private:
	static double round(const Numbers& O, double x) { std::uint64_t space; O.from_doubles(1, &x, &space); O.to_doubles(1, &space, &x); return x; }
	bool ready = false;
	Array points, sources;
	std::vector<Array> targets;
};
