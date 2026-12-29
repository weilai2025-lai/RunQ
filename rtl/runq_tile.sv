/* One physical local bank. The first word is written only on a bus handshake.
 * Port contract: one outstanding read; never overwrite a stalled response.
 * Neither reset nor a simulator preloads the array. ASIC: replace the array
 * process with a single-port synchronous macro and an equivalent output hold.
 */
module runq_tile #(
    parameter integer AW = 10,
    parameter integer WORDS = 816,
    parameter integer BUS_AW = 40
) (
    input  wire clk, rst_n,
    input  wire start,                 // start only when idle
    input  wire [BUS_AW-1:0] base_byte,
    output wire idle,
    output wire cmd_valid, input wire cmd_ready,
    output reg [BUS_AW-1:0] cmd_byte,
    output wire [15:0] cmd_words,
    input  wire data_valid, output wire data_ready,
    input  wire [31:0] data_word,
    input  wire data_last, data_error,
    output reg loaded, fault,
    input  wire rd_valid, output wire rd_ready,
    input  wire [AW-1:0] rd_index,
    output reg rsp_valid, input wire rsp_ready,
    output reg [31:0] rsp_word
);
    // Local addresses are word numbers. The external command uses byte addresses.
    localparam [1:0] WAIT_START=0, REQUEST=1, FILL=2, DRAIN=3;
    reg [1:0] state;
    reg [AW-1:0] wr_index;
    (* ram_style = "block" *) reg [31:0] bank [0:(1<<AW)-1];
    assign idle = rst_n && state==WAIT_START && !rsp_valid;
    assign cmd_words = WORDS;
    assign cmd_valid = rst_n && state==REQUEST;
    assign data_ready = rst_n && (state==FILL || state==DRAIN);
    assign rd_ready = idle && !start && loaded && !fault && rd_index < WORDS;
    wire accept_read = rd_valid && rd_ready;
    wire beat = data_valid && data_ready;
    wire final_word = wr_index == WORDS-1;
    wire write_word = beat && state==FILL && !data_error && (data_last==final_word);
    wire [AW-1:0] address = write_word ? wr_index : rd_index;

    // No asynchronous read, array reset, initial block or simulation file I/O.
    always @(posedge clk) begin
        if (write_word) bank[address] <= data_word;
        else if (accept_read) rsp_word <= bank[address];
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= WAIT_START;
            wr_index <= 0;
            loaded <= 0;
            fault <= 0;
            cmd_byte <= 0;
            rsp_valid <= 0;
        end else begin
            if (rsp_valid && rsp_ready) rsp_valid <= 0;
            if (accept_read) rsp_valid <= 1;
            case (state)
                WAIT_START: if (start && idle) begin
                    loaded <= 0;
                    wr_index <= 0;
                    cmd_byte <= base_byte;
                    if ((base_byte[1:0] != 0) || base_byte > ({BUS_AW{1'b1}} - (4*WORDS-1))) begin
                        fault <= 1;
                    end else begin
                        fault <= 0;
                        state <= REQUEST;
                    end
                end
                REQUEST: if (cmd_valid && cmd_ready) state <= FILL;
                FILL: if (beat) begin
                    if (data_error || data_last != final_word) begin
                        loaded <= 0;
                        fault <= 1;
                        state <= data_last ? WAIT_START : DRAIN;
                    end else if (final_word) begin
                        loaded <= 1;
                        state <= WAIT_START;
                    end else begin
                        wr_index <= wr_index + 1'b1;
                    end
                end
                DRAIN: if (beat && data_last) state <= WAIT_START;
                default: begin state <= WAIT_START; fault <= 1; loaded <= 0; end
            endcase
        end
    end
endmodule
