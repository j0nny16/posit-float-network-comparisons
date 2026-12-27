#pragma once
// problems.hpp: what the networks learn
//
//   image        the brightness at (x, y) of a picture, in [-1, 1]                         (Sitzmann et al. 2020)
//   heat         u_t = a u_xx on a rod, 0 at both ends, sin(pi x) at the start              u = exp(-a pi^2 t) sin(pi x)
//   plate        u_xx + u_yy = 0 on a square, sin(pi x) at one edge, 0 at the others         u = sin(pi x) sinh(pi (1 - y)) / sinh(pi)
//   convection   u_t + b u_x = 0 on a circle, sin(x) at the start                           u = sin(x - b t)
//
// The last three learn from the equation, the start and the edges only (Raissi et al. 2017), and are compared with the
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

struct ProblemOptions {
	std::string name;
	std::size_t points = 0;                              // per side of the grid
	double coefficient = 0;                              // a or b of the equation, 0: 0.1 and 30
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
			double width = 1, coefficient = o.coefficient;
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
			else throw std::invalid_argument("There is no problem " + name);
			rows.inner = edge * edge;
			for (std::size_t j = 0; j < edge; ++j) for (std::size_t i = 0; i < edge; ++i) point(width * double(i) / last, double(j) / last);
			fixed([&](double s) { return Point(width * s, 0); }, [&](double s) { return solution(width * s, 0); });
			if (name == "convection") {
				circle = value_rows.size() / 2;
				for (const double x : { 0.0, width }) for (std::size_t i = 0; i < edge; ++i) point(x, double(i) / last);
			}
			else {
				fixed([](double s) { return Point(0, s); }, zero);
				fixed([](double s) { return Point(1, s); }, zero);
				if (name == "plate") fixed([](double s) { return Point(s, 1); }, zero);
			}
			// judged between the points it learns from
			for (std::size_t j = 0; j < edge; ++j) for (std::size_t i = 0; i < edge; ++i) {
				const double x = width * (double(i) + 0.5) / double(edge), t = (double(j) + 0.5) / double(edge);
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
			const std::size_t n = rows.inner, a = rows.first(terms[0].coordinate, terms[0].derivative), b = rows.first(terms[1].coordinate, terms[1].derivative);
			O.combine(n, out.at(a), terms[0].factor, out.at(b), terms[1].factor, error.at());
			add(n, 1);
			O.scale(n, error.at(), 2 * terms[0].factor * by / double(n), delta.at(a));
			O.scale(n, error.at(), 2 * terms[1].factor * by / double(n), delta.at(b));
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
	struct Fixed { std::size_t first; std::vector<double> target; };
	std::vector<Fixed> known;
	std::size_t circle = 0;                              // from here on `edge` points that have to equal the `edge` behind them. 0: none
	const double border;
	double by = 1;

private:
	static double round(const Numbers& O, double x) { std::uint64_t space; O.from_doubles(1, &x, &space); O.to_doubles(1, &space, &x); return x; }
	bool ready = false;
	Array points;
	std::vector<Array> targets;
};
