#pragma once
// png.hpp: writes a square grey image as PNG. Without compression, which keeps this short: the images are small
#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

inline void write_png(const std::string& name, const std::vector<unsigned char>& grey, std::size_t edge) {
	static const std::array<std::uint32_t, 256> table = [] {
		std::array<std::uint32_t, 256> t{};
		for (std::uint32_t i = 0; i < 256; ++i) { t[i] = i; for (int k = 0; k < 8; ++k) t[i] = t[i] & 1 ? 0xEDB88320u ^ (t[i] >> 1) : t[i] >> 1; }
		return t;
	}();
	std::string file = "\x89PNG\r\n\x1a\n";
	const auto number = [](std::uint32_t x) { return std::string{ char(x >> 24), char(x >> 16), char(x >> 8), char(x) }; };
	const auto chunk = [&](const std::string& body) {                        // body: the name of the chunk and its data
		std::uint32_t crc = ~0u;
		for (const char c : body) crc = table[(crc ^ std::uint8_t(c)) & 255] ^ (crc >> 8);
		file += number(std::uint32_t(body.size() - 4)) + body + number(~crc);
	};
	chunk("IHDR" + number(std::uint32_t(edge)) + number(std::uint32_t(edge)) + std::string("\x08\0\0\0\0", 5));
	std::string rows;
	for (std::size_t y = 0; y < edge; ++y) { rows += '\0'; rows.append(reinterpret_cast<const char*>(grey.data()) + y * edge, edge); }
	std::uint32_t a = 1, b = 0;
	for (const char c : rows) { a = (a + std::uint8_t(c)) % 65521; b = (b + a) % 65521; }
	std::string data = "\x78\x01";
	for (std::size_t i = 0; i < rows.size(); i += 65535) {
		const std::size_t n = std::min<std::size_t>(65535, rows.size() - i);
		data += std::string{ char(i + n == rows.size()), char(n), char(n >> 8), char(~n), char(~n >> 8) } + rows.substr(i, n);
	}
	chunk("IDAT" + data + number(b << 16 | a));
	chunk("IEND");
	std::ofstream(name, std::ios::binary) << file;
}
