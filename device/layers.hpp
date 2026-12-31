#pragma once
// layers.hpp: the products of PositNN's layers on a graphics card, for one posit type
//
// Fully connected layers, convolutions, transposed convolutions and the gradients of all three are products of
// matrices for matmul.hpp, which rounds every exact sum once. So the results have the bits of the processor.
//
// Whether the card is faster depends on the layer: a small one takes longer to copy than to compute. So the first calls
// of every layer run on both, the bits are compared, and the faster one computes the calls that follow. Later both are
// timed again, now and then, as the numbers in a network change while it learns
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include <universal/number/posit/posit.hpp>
#include <positnn/positnn>
#include "matmul.hpp"
#include "report.hpp"

#if defined(HL_THREADS) && HL_THREADS > 1
#error "layers.hpp: the layers share the card, so there must be only one of them at a time"
#endif

namespace device {

enum class Use { never, automatic, always };

template<unsigned nbits, unsigned es>
class Layers : public vectorized::Accelerator<nbits, es> {
public:
	using P = sw::universal::posit<nbits, es>;
	using Shape = vectorized::Convolution;

	Layers(const cl::Device& device, const posit_cl::Settings& settings, Use u = Use::automatic)
		: use(u), d(device), product(d, settings), program(d, posit_cl::configuration_definitions(nbits, es) + posit_cl::kernels::layers), windows(program["windows"]),
		  a(d), b(d), out(d), seen(d), most_entries(std::min(d.info<cl_ulong>(CL_DEVICE_MAX_MEM_ALLOC_SIZE), d.info<cl_ulong>(CL_DEVICE_GLOBAL_MEM_SIZE) / 6) / (nbits <= 8 ? 6 : nbits <= 16 ? 10 : 24)) {}

	void matmul(std::size_t rows, std::size_t columns, std::size_t terms, P const* x, std::size_t x_row, std::size_t x_column,
	            P const* y, std::size_t y_row, std::size_t y_column, P const* addend, P* c) override {
		decide({ product_of_matrices, rows, columns, terms, x_column == 1, y_column == 1, addend != nullptr }, rows * columns, c,
			[&](P* to, Choice& layer) {
				const std::size_t K = terms + (addend != nullptr);
				if (!fits(K, std::max(rows, columns))) return Answer::unsuited;
				bool nar = false;
				const posit_cl::View A = addend ? lines(a, rows, terms, x, x_row, x_column, nar, [](std::size_t) { return P(1); }) : lines(a, rows, terms, x, x_row, x_column, nar);
				const posit_cl::View B = addend ? lines(b, columns, terms, y, y_row, y_column, nar, [&](std::size_t j) { return addend[j]; }) : lines(b, columns, terms, y, y_row, y_column, nar);
				if (nar) return Answer::not_now;
				multiply(rows, columns, K, A, B, layer.outlook(0));
				copy(out->take(), to, rows * columns);
				out->done();
				return Answer::done;
			},
			[&](P* to) { vectorized::processor::matmul<nbits, es>(rows, columns, terms, x, x_row, x_column, y, y_row, y_column, addend, to); });
	}

	void convolution(Shape const& C, P const* input, P const* weight, P const* bias, P* output) override {
		decide(key(windows_of_input, C, bias), C.batch * C.out_channels * C.out_h * C.out_w, output,
			[&](P* to, Choice& layer) {
				const std::size_t terms = C.in_channels * C.kernel_h * C.kernel_w, pixels = C.out_h * C.out_w;
				bool nar = false;
				if (!fits(terms + 1, std::max(C.out_channels, pixels)) || !upload(C, input, nar)) return Answer::unsuited;
				const posit_cl::View W = bias ? lines(b, C.out_channels, terms, weight, terms, 1, nar, [&](std::size_t j) { return bias[j]; }) : lines(b, C.out_channels, terms, weight, terms, 1, nar);
				if (nar) return Answer::not_now;
				const Window w{ C.out_h, C.out_w, C.kernel_h, C.kernel_w, int(C.stride), -int(C.padding), -int(C.padding), int(C.dilation) };
				in_parts(C, w, bias != nullptr, W, layer.outlook(0), [&](P const* from, std::size_t first, std::size_t n) {
					parallel_blocks(C.out_channels * n, 1 + 65536 / pixels, 1, [&](std::size_t begin, std::size_t end) {
						for (std::size_t i = begin; i < end; ++i) std::copy_n(from + i * pixels, pixels, to + ((first + i % n) * C.out_channels + i / n) * pixels);
					});
				});
				return Answer::done;
			},
			[&](P* to) { vectorized::processor::convolution<nbits, es>(C, input, weight, bias, to); });
	}

	// With a stride most of the kernel meets the gaps between the pixels of the input. Which part does not depends on the
	// place of the output pixel modulo the stride, so there is one product for each place
	void transposed_convolution(Shape const& C, P const* input, P const* weight, P const* bias, P* output) override {
		decide(key(windows_of_gaps, C, bias), C.batch * C.out_channels * C.out_h * C.out_w, output,
			[&](P* to, Choice& layer) {
				bool nar = false;
				if (!fits(C.in_channels * C.kernel_h * C.kernel_w + 1, std::max(C.out_channels, C.out_h * C.out_w)) || !upload(C, input, nar)) return Answer::unsuited;
				for (std::size_t place = 0; place < C.stride * C.stride; ++place) {
					const std::size_t py = place / C.stride, px = place % C.stride;
					if (py >= C.out_h || px >= C.out_w) continue;
					const Taps ty(py, C.kernel_h, C), tx(px, C.kernel_w, C);
					const std::size_t height = (C.out_h - py + C.stride - 1) / C.stride, width = (C.out_w - px + C.stride - 1) / C.stride, taps = ty.k.size() * tx.k.size(), terms = C.in_channels * taps;
					const auto scatter = [&](std::size_t image, std::size_t channel, auto&& value) {
						P* const at = to + (image * C.out_channels + channel) * C.out_h * C.out_w;
						for (std::size_t y = 0; y < height; ++y) for (std::size_t x = 0; x < width; ++x) at[(py + y * C.stride) * C.out_w + px + x * C.stride] = value(y * width + x);
					};
					if (taps == 0) {
						for (std::size_t i = 0; i < C.batch * C.out_channels; ++i) scatter(i / C.out_channels, i % C.out_channels, [&](std::size_t) { return bias ? bias[i % C.out_channels] : P(0); });
						continue;
					}
					const std::size_t K = terms + (bias != nullptr);
					P* const w = room(b, C.out_channels * K).fill();
					bool bad = false;
					for (std::size_t j = 0; j < C.out_channels; ++j) {
						P* line = w + j * K;
						for (std::size_t i = 0; i < C.in_channels; ++i) for (const std::size_t ky : ty.k) for (const std::size_t kx : tx.k) {
							*line = weight[((i * C.out_channels + j) * C.kernel_h + ky) * C.kernel_w + kx];
							bad |= (line++)->isnar();
						}
						if (bias) { *line = bias[j]; bad |= bias[j].isnar(); }
					}
					b->give();
					nar |= bad;
					if (nar) return Answer::not_now;
					const Window window{ height, width, ty.k.size(), tx.k.size(), 1, ty.first, tx.first, ty.gap };
					in_parts(C, window, bias != nullptr, posit_cl::View(*b, K, 1), layer.outlook(place), [&](P const* from, std::size_t first, std::size_t n) {
						const std::size_t pixels = height * width;
						parallel_blocks(C.out_channels * n, 1 + 16384 / pixels, 1, [&](std::size_t begin, std::size_t end) {
							for (std::size_t i = begin; i < end; ++i) scatter(first + i % n, i / n, [&](std::size_t pixel) { return from[i * pixels + pixel]; });
						});
					});
				}
				return Answer::done;
			},
			[&](P* to) { vectorized::processor::transposed_convolution<nbits, es>(C, input, weight, bias, to); });
	}

	void convolution_gradient(Shape const& C, P const* input, P const* delta, P* dweight) override {
		const std::size_t columns = C.in_channels * C.kernel_h * C.kernel_w;
		decide(key(gradient_of_windows, C, nullptr), C.out_channels * columns, dweight,
			[&](P* to, Choice& layer) {
				const std::size_t pixels = C.out_h * C.out_w, K = C.batch * pixels;
				bool nar = false;
				if (!fits(K, std::max(C.out_channels, columns)) || !upload(C, input, nar)) return Answer::unsuited;
				P* const e = room(b, C.out_channels * K).fill();                 // the pixels of a channel in one piece
				std::atomic<bool> bad{ false };
				parallel_blocks(C.out_channels * C.batch, 1 + 65536 / pixels, 1, [&](std::size_t begin, std::size_t end) {
					bool found = false;
					for (std::size_t i = begin; i < end; ++i) found |= copy_line(delta + (i % C.batch * C.out_channels + i / C.batch) * pixels, e + i * pixels, pixels);
					if (found) bad = true;
				});
				b->give();
				if (nar || bad) return Answer::not_now;
				run_windows(C, { C.out_h, C.out_w, C.kernel_h, C.kernel_w, int(C.stride), -int(C.padding), -int(C.padding), int(C.dilation) }, false, 0, C.batch);
				multiply(C.out_channels, columns, K, { *b, K, 1 }, { seen, 1, columns }, layer.outlook(0));
				copy(out->take(), to, C.out_channels * columns);
				out->done();
				return Answer::done;
			},
			[&](P* to) { vectorized::processor::convolution_gradient<nbits, es>(C, input, delta, to); });
	}

	bool working() const { return !broken; }
	std::size_t on_card() const { return calls_on_card; }          // calls that the card computed
	// the seconds that the card saves in one call of every layer, by the last comparison
	double saved() const {
		double sum = 0;
		for (const auto& [k, c] : choices) if (c.trials > 0) sum += std::max(c.host - c.card, 0.0);
		return sum;
	}
	// one line for every kind of layer that was timed
	void report() const {
		static const char* const names[] = { "matrix product", "convolution", "transposed convolution", "gradient of a convolution" };
		for (const auto& [k, c] : choices) {
			if (c.trials == 0) continue;
			std::string shape;
			if (k[0] == product_of_matrices) shape = posit_cl::format_text("%zu x %zu, %zu terms", k[1], k[2], k[3]);
			else shape = posit_cl::format_text("%zu x %zux%zux%zu, %zux%zux%zu, kernel %zu, stride %zu", k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[10]);
			std::printf("  posit<%u,%u> %-25s %-52s processor %8.3f ms, card %8.3f ms -> %s\n", nbits, es, names[k[0]], shape.c_str(), c.host * 1e3, c.card * 1e3, c.faster ? "card" : "processor");
		}
	}
	Use use;
	bool finer = false;                                   // for tests: with a digit more at once, not only after many open entries

private:
	enum Kind : std::size_t { product_of_matrices, windows_of_input, windows_of_gaps, gradient_of_windows };
	enum class Answer { done, unsuited, not_now };        // not now: there is a NaR, and the processor knows best what follows
	using Key = std::array<std::size_t, 13>;
	static Key key(Kind kind, Shape const& C, P const* bias) {
		return { kind, C.batch, C.in_channels, C.in_h, C.in_w, C.out_channels, C.out_h, C.kernel_h, C.kernel_w, C.padding, C.stride, C.dilation * 65536 + C.out_w, bias != nullptr };
	}
	static constexpr int enough = 4;                      // calls on both, of which the first one does not count
	struct Choice {
		std::size_t calls = 0, again = 100;
		int trials = 0, open = enough;
		double host = 0, card = 0;
		bool faster = false, unsuited = false;
		std::map<std::size_t, posit_cl::Outlook> outlooks;
		posit_cl::Outlook& outlook(std::size_t i) { return outlooks[i]; }
	};
	// the rows and columns of the output, those of the window, and where it is: see kernels/layers.cl
	struct Window { std::size_t out_h, out_w, high, wide; int move, top, left, gap; };
	// Which elements of a kernel of a transposed convolution meet pixels, for the output pixels p, p + stride, ... The
	// element k[t] of the first one meets the pixel first + t gap
	struct Taps {
		Taps(std::size_t p, std::size_t size, Shape const& C) {
			for (std::size_t i = 0; i < size; ++i) {
				const long at = long(p + C.padding) - long(i * C.dilation), s = long(C.stride);
				if (((at % s) + s) % s != 0) continue;
				if (k.empty()) first = int(at / s);
				k.push_back(i);
			}
			gap = -int(C.dilation / std::gcd(C.dilation, C.stride));
		}
		std::vector<std::size_t> k;
		int first = 0, gap = 0;
	};

	template<class Card, class Host> void decide(Key const& k, std::size_t size, P* to, Card&& card, Host&& host) {
		if (broken || use == Use::never) return host(to);
		Choice& c = choices[k];
		if (c.unsuited) return host(to);
		++c.calls;
		if (use == Use::always) {
			if (!attempt(card, to, c)) host(to);
			return;
		}
		if (c.calls >= c.again) {                         // the numbers may be others by now
			c.again *= 10;
			if (std::max(c.host, c.card) < 2.5 * std::min(c.host, c.card)) { c.open = enough; c.trials = 0; }
		}
		if (c.open > 0) return compare(c, size, to, card, host);
		if (c.faster && attempt(card, to, c)) return;
		host(to);
	}
	template<class Card, class Host> void compare(Choice& c, std::size_t size, P* to, Card&& card, Host&& host) {
		const auto seconds = [](auto&& f) {
			const auto start = std::chrono::steady_clock::now();
			f();
			return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		};
		bool answered = false;
		const double on_host = seconds([&] { host(to); });
		if (other.size() < size) other.resize(size);
		const double on_card = seconds([&] { answered = attempt(card, other.data(), c); });
		if (!answered) return;
		if (std::memcmp(static_cast<const void*>(to), static_cast<const void*>(other.data()), size * sizeof(P)) != 0) return give_up("its results differ from those of the processor");
		--c.open;
		if (c.trials++ <= 1) { c.host = on_host; c.card = on_card; }
		else { c.host = std::min(c.host, on_host); c.card = std::min(c.card, on_card); }
		if (c.trials == 2 && std::max(c.host, c.card) > 4 * std::min(c.host, c.card)) c.open = 0;
		c.faster = c.card < c.host;
	}
	template<class Card> bool attempt(Card&& card, P* to, Choice& c) {
		try {
			const Answer x = card(to, c);
			c.unsuited = x == Answer::unsuited;
			calls_on_card += x == Answer::done;
			return x == Answer::done;
		}
		catch (const cl::Error& e) { give_up(e.what()); return false; }
	}
	void give_up(const char* why) {
		broken = true;
		std::fflush(stdout);
		std::fprintf(stderr, "The graphics card is not used any more for posit<%u,%u>: %s. The processor computes the rest\n", nbits, es, why);
	}

	bool fits(std::size_t K, std::size_t lines) const { return K <= posit_cl::Matmul<nbits, es>::largest_K && K * lines <= most_entries; }

	// ----- copies. Those from the processor say whether there is a NaR
	static bool copy_line(P const* from, P* to, std::size_t n) {
		using Code = std::conditional_t<nbits <= 8, std::uint8_t, std::conditional_t<nbits <= 16, std::uint16_t, std::uint32_t>>;
		std::memcpy(static_cast<void*>(to), static_cast<const void*>(from), n * sizeof(P));
		Code found = 0;
		for (std::size_t i = 0; i < n; ++i) {
			Code x;
			std::memcpy(&x, static_cast<const void*>(from + i), sizeof x);
			found = Code(found | Code(x == Code(Code(1) << (nbits - 1))));
		}
		return found != 0;
	}
	static bool copy(P const* from, P* to, std::size_t n) {
		std::atomic<bool> nar{ false };
		parallel_blocks(n, 65536, 64, [&](std::size_t begin, std::size_t end) { if (copy_line(from + begin, to + begin, end - begin)) nar = true; });
		return nar;
	}
	using Memory = std::unique_ptr<cl::Shared<P>>;
	struct Lazy : Memory {
		explicit Lazy(const cl::Device& d) : device(&d) {}
		const cl::Device* device;
	};
	static cl::Shared<P>& room(Lazy& m, std::size_t n) {
		if (!m || !m->use(n)) {
			m.reset();
			m.reset(new cl::Shared<P>(*m.device, n + n / 8));
			m->use(n);
		}
		return *m;
	}
	// The lines of a matrix, number k of line n at x[n line_step + k step]
	static posit_cl::View lines(Lazy& m, std::size_t n, std::size_t terms, P const* x, std::size_t line_step, std::size_t step, bool& nar) {
		if ((step == 1 && line_step == terms) || (line_step == 1 && step == n)) {
			nar |= copy(x, room(m, n * terms).fill(), n * terms);
			m->give();
			return { *m, line_step, step };
		}
		return lines(m, n, terms, x, line_step, step, nar, nullptr);
	}
	// the same with one number more at the end of every line
	template<class Last> static posit_cl::View lines(Lazy& m, std::size_t n, std::size_t terms, P const* x, std::size_t line_step, std::size_t step, bool& nar, Last&& last) {
		constexpr bool more = !std::is_same_v<std::decay_t<Last>, std::nullptr_t>;
		const std::size_t K = terms + more;
		P* const to = room(m, n * K).fill();
		std::atomic<bool> bad{ false };
		parallel_blocks(n, 1 + 65536 / K, 1, [&](std::size_t begin, std::size_t end) {
			bool found = false;
			for (std::size_t i = begin; i < end; ++i) {
				P* const line = to + i * K;
				if (step == 1) found |= copy_line(x + i * line_step, line, terms);
				else for (std::size_t k = 0; k < terms; ++k) { line[k] = x[i * line_step + k * step]; found |= line[k].isnar(); }
				if constexpr (more) { line[terms] = last(i); found |= line[terms].isnar(); }
			}
			if (found) bad = true;
		});
		m->give();
		nar |= bad;
		return { *m, K, 1 };
	}
	bool upload(Shape const& C, P const* input, bool& nar) {
		const std::size_t n = C.batch * C.in_channels * C.in_h * C.in_w;
		if (n > most_entries) return false;
		nar |= copy(input, room(a, n).fill(), n);
		a->give();
		return true;
	}

	// ----- on the card
	void run_windows(Shape const& C, Window const& w, bool ones, std::size_t first, std::size_t images) {
		const std::size_t pixels = images * w.out_h * w.out_w;
		seen.grow(pixels * (C.in_channels * w.high * w.wide + ones));
		windows.set(*a, first, w.out_h, w.out_w, C.in_channels, C.in_h, C.in_w, w.high, w.wide, w.move, w.top, w.left, w.gap, int(ones), seen);
		windows.run(d, { w.high * w.wide, C.in_channels, pixels });
	}
	void multiply(std::size_t rows, std::size_t columns, std::size_t K, posit_cl::View const& x, posit_cl::View const& y, posit_cl::Outlook& outlook) {
		if (finer) outlook.finer = decltype(product)::has_finer;
		product(rows, columns, K, x, y, room(out, rows * columns).get(), nullptr, false, &outlook);
	}
	// as many images at a time as the memory holds. take(result, first image, images), with result[channel][image][pixel]
	template<class Take> void in_parts(Shape const& C, Window const& w, bool ones, posit_cl::View const& weights, posit_cl::Outlook& outlook, Take&& take) {
		const std::size_t K = C.in_channels * w.high * w.wide + ones, pixels = w.out_h * w.out_w, together = std::max<std::size_t>(most_entries / (K * pixels), 1);
		for (std::size_t first = 0; first < C.batch; first += together) {
			const std::size_t n = std::min(together, C.batch - first);
			run_windows(C, w, ones, first, n);
			multiply(C.out_channels, n * pixels, K, weights, { seen, K, 1 }, outlook);
			take(out->take(), first, n);
			out->done();
		}
	}

	const cl::Device& d;
	posit_cl::Matmul<nbits, es> product;
	cl::Program program;
	cl::Kernel windows;
	Lazy a, b, out;
	cl::Buffer<P> seen;
	std::size_t most_entries, calls_on_card = 0;
	std::map<Key, Choice> choices;
	std::vector<P> other;
	bool broken = false;
};

} // namespace device
