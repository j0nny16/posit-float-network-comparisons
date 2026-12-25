// layers.cl: a convolution as a product of matrices. CODE is the type of an encoding.
//
// Row number "pixel" of out holds what one output pixel sees: for every input channel a window of high x wide pixels,
// zeros behind the border, and with "ones" a 1 for the bias. The window of the output pixel (y, x) begins at
// (y move + top, x move + left), and its pixels lie "gap" apart, which may be negative
#define ONE (1 << (N - 2))
kernel void windows(global const CODE* restrict x, int first, int out_h, int out_w, int channels, int in_h, int in_w, int high, int wide,
                    int move, int top, int left, int gap, int ones, global CODE* restrict out) {
	const int k = get_global_id(0), channel = get_global_id(1), pixel = get_global_id(2);
	const int size = high * wide, row = size * channels + ones, at = pixel % (out_h * out_w), image = first + pixel / (out_h * out_w);
	const int r = at / out_w * move + top + k / wide * gap, c = at % out_w * move + left + k % wide * gap;
	const bool inside = r >= 0 && r < in_h && c >= 0 && c < in_w;
	global CODE* const to = out + (size_t)pixel * row;
	to[channel * size + k] = inside ? x[(((size_t)image * channels + channel) * in_h + r) * in_w + c] : (CODE)0;
	if (ones && channel == 0 && k == 0) to[row - 1] = ONE;
}
