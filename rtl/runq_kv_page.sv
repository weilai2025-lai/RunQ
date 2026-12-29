/* One local page: 16 positions of one layer, K/V plane and KV head.
 * 32 words per token, four adjacent signed B-bit lanes per word.
 * One owner arbitrates refill, writeback and compute. Start a new mapping
 * only when quiescent. External backing storage and eviction are not here.
 */
module runq_kv_page #(
    parameter integer B=10
)(
    input wire clk, rst_n, invalidate,
    input wire req_valid, output wire req_ready,
    input wire wr, input wire [3:0] pos_in_page, input wire [4:0] chunk,
    input wire [4*B-1:0] write_codes,
    output reg rsp_valid, input wire rsp_ready,
    output reg [4*B-1:0] read_codes, output reg rsp_miss,
    output wire idle
);
    (* ram_style = "block" *) reg [4*B-1:0] data [0:511];
    // Clear ownership, not the payload array. A read miss consumes a request
    // and returns a miss response so that the same port can accept a refill.
    reg [511:0] present;
    wire [8:0] index = {pos_in_page,chunk};
    assign idle = rst_n && !rsp_valid;
    assign req_ready = idle && !invalidate;
    wire transfer = req_valid && req_ready;
    always @(posedge clk) begin
        if (transfer) begin
            if (wr) data[index] <= write_codes;
            else read_codes <= data[index];
        end
    end
    always @(posedge clk) begin
        if (!rst_n) begin
            rsp_valid <= 0;
            rsp_miss <= 0;
            present <= 0;
        end else begin
            if (rsp_valid && rsp_ready) rsp_valid <= 0;
            if (idle && invalidate) present <= 0;
            else if (transfer && wr) present[index] <= 1;
            else if (transfer) begin
                rsp_valid <= 1;
                rsp_miss <= !present[index]; // ignore read_codes on a miss
            end
        end
    end
endmodule
