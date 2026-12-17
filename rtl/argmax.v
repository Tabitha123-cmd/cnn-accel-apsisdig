// Sequential 10-logit int32 argmax comparator (smallest index wins on tie)
`default_nettype none

module argmax (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               valid_in,
    input  wire        [3:0]  idx_in,
    input  wire signed [31:0] logit_in,
    output reg         [3:0]  best_idx,
    output reg  signed [31:0] best_val
);
    always @(posedge clk) begin
        if (!rst_n) begin
            best_idx <= 4'd0;
            best_val <= 32'sd0;
        end else if (clear) begin
            best_idx <= 4'd0;
            best_val <= -32'sh80000000;
        end else if (valid_in) begin
            if ((idx_in == 4'd0) || (logit_in > best_val)) begin
                best_idx <= idx_in;
                best_val <= logit_in;
            end
        end
    end
endmodule

`default_nettype wire
