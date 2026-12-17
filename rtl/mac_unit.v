// Serial Multiply-Accumulate Unit: acc <= acc + uint8(a) * int8(w)
`default_nettype none

module mac_unit (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear_bias,
    input  wire               acc_en,
    input  wire signed [31:0] bias_in,
    input  wire        [7:0]  a_in,
    input  wire signed [7:0]  w_in,
    output reg  signed [31:0] acc
);
    wire signed [8:0]  a_signed = $signed({1'b0, a_in});
    wire signed [16:0] prod     = a_signed * w_in;

    always @(posedge clk) begin
        if (!rst_n) begin
            acc <= 32'sd0;
        end else if (clear_bias) begin
            acc <= bias_in;
        end else if (acc_en) begin
            acc <= acc + {{15{prod[16]}}, prod};
        end
    end
endmodule

`default_nettype wire
