/* Table lookup only, not the full normalizer. The host transmits rsqrt.bin as
 * 256 little-endian words. The 24-bit unsigned code has 23 fractional bits.
 * The owner asserts quiescent only with no outstanding normalization requests.
 */
module runq_rsqrt_table (
    input wire clk, rst_n,
    input wire load_valid, output wire load_ready,
    input wire quiescent, input wire [39:0] image_byte,
    output wire cmd_valid, input wire cmd_ready,
    output wire [39:0] cmd_byte, output wire [15:0] cmd_words,
    input wire data_valid, output wire data_ready,
    input wire [31:0] data_word, input wire data_last, data_error,
    output wire loaded, fault,
    input wire index_valid, output wire index_ready,
    input wire [7:0] index, input wire [15:0] tag,
    output wire value_valid, input wire value_ready,
    output wire [23:0] value, output reg [15:0] value_tag
);
    wire idle;
    wire [31:0] word;
    assign load_ready = quiescent && idle;
    assign value = word[23:0];
    always @(posedge clk) begin
        if (index_valid && index_ready) value_tag <= tag;
    end
    runq_tile #(.AW(8),.WORDS(256)) lut_bank (
        .clk(clk),.rst_n(rst_n),.start(load_valid && load_ready),.idle(idle),
        .base_byte(image_byte),.cmd_valid(cmd_valid),.cmd_ready(cmd_ready),
        .cmd_byte(cmd_byte),.cmd_words(cmd_words),.data_valid(data_valid),
        .data_ready(data_ready),.data_word(data_word),.data_last(data_last),
        .data_error(data_error || (|data_word[31:24])),.loaded(loaded),.fault(fault),
        .rd_valid(index_valid),.rd_ready(index_ready),.rd_index(index),
        .rsp_valid(value_valid),.rsp_ready(value_ready),.rsp_word(word));
endmodule
