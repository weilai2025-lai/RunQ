/* One row, 3072 int8 activations. This is a handoff microarchitecture, not
 * a complete decoder. The producer streams four consecutive int8 codes per
 * word, least-significant byte first. Weights and U0.32 coefficients arrive
 * over a physical memory interface. Result has 32 fractional bits, before E08.
 */
module runq_wq_row (
    input wire clk, rst_n,
    input wire start_valid, output wire start_ready,
    input wire [39:0] image_byte,
    output wire cmd_valid, input wire cmd_ready,
    output wire [39:0] cmd_byte, output wire [15:0] cmd_words,
    input wire data_valid, output wire data_ready,
    input wire [31:0] data_word, input wire data_last, data_error,
    input wire act_valid, output wire act_ready, input wire [31:0] act_word,
    output wire result_valid, input wire result_ready,
    output wire signed [63:0] result, output wire error
);
    localparam [3:0] IDLE=0, LOAD=1, W_REQ=2, W_HOLD=3, C_REQ=4,
                     C_HOLD=5, DONE=6, BAD=7;
    reg [3:0] state;
    reg [5:0] grp;
    reg [3:0] beat;
    reg signed [23:0] dot;
    reg signed [63:0] sum;
    wire idle_bank, loaded, fault, rd_ready, rsp_valid;
    wire [31:0] rsp_word;
    assign start_ready = rst_n && state==IDLE && idle_bank;
    wire fire = start_valid && start_ready;
    wire [9:0] address = state==C_REQ ? (10'd768 + {4'b0,grp}) : {grp,beat};
    wire read_req = state==W_REQ || state==C_REQ;
    wire take_rsp = rst_n && (state==C_HOLD || (state==W_HOLD && act_valid));
    assign act_ready = rst_n && state==W_HOLD && rsp_valid;
    assign result_valid = rst_n && state==DONE;
    assign result = sum;
    assign error = state==BAD;
    runq_tile #(.AW(10),.WORDS(816)) store (
        .clk(clk),.rst_n(rst_n),.start(fire),.idle(idle_bank),.base_byte(image_byte),
        .cmd_valid(cmd_valid),.cmd_ready(cmd_ready),.cmd_byte(cmd_byte),.cmd_words(cmd_words),
        .data_valid(data_valid),.data_ready(data_ready),.data_word(data_word),
        .data_last(data_last),.data_error(data_error),.loaded(loaded),.fault(fault),
        .rd_index(address),.rd_valid(read_req),.rd_ready(rd_ready),
        .rsp_valid(rsp_valid),.rsp_ready(take_rsp),.rsp_word(rsp_word));

    function automatic signed [23:0] mul8(input [7:0] a, input [7:0] b);
        reg signed [15:0] prod;
        begin
            prod = $signed(a) * $signed(b);
            mul8 = {{8{prod[15]}},prod};
        end
    endfunction
    wire signed [23:0] partial_dot =
        mul8(act_word[7:0],rsp_word[7:0]) + mul8(act_word[15:8],rsp_word[15:8]) +
        mul8(act_word[23:16],rsp_word[23:16]) + mul8(act_word[31:24],rsp_word[31:24]);
    // Zero-extend the unsigned multiplier *before* interpreting it as signed.
    wire signed [32:0] coefficient = $signed({1'b0,rsp_word});
    wire signed [56:0] scaled = dot * coefficient;
    wire signed [63:0] scaled64 = {{7{scaled[56]}},scaled};

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE; grp <= 0; beat <= 0; dot <= 0; sum <= 0;
        end else case (state)
            IDLE: if (fire) begin
                grp <= 0; beat <= 0; dot <= 0; sum <= 0; state <= LOAD;
            end
            LOAD: if (fault) state <= BAD; else if (loaded) state <= W_REQ;
            W_REQ: if (rd_ready) state <= W_HOLD;
            W_HOLD: if (act_valid && act_ready) begin
                dot <= dot + partial_dot;
                if (beat==15) state <= C_REQ;
                else begin beat <= beat + 1'b1; state <= W_REQ; end
            end
            C_REQ: if (rd_ready) state <= C_HOLD;
            C_HOLD: if (rsp_valid && take_rsp) begin
                sum <= sum + scaled64;
                if (grp==47) state <= DONE;
                else begin
                    grp <= grp + 1'b1; dot <= 0; beat <= 0; state <= W_REQ;
                end
            end
            DONE: if (result_ready) state <= IDLE;
            BAD: state <= BAD; // reset both ends of the DMA channel to recover
            default: state <= BAD;
        endcase
    end
endmodule
