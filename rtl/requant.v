// Fixed-point requantization + ReLU + uint8 clamp (1 pipeline cycle)
// y = clamp(((acc * M0) + (1 << (shift - 1))) >>> shift, 0, 255)
`default_nettype none

module requant (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               valid_in,
    input  wire signed [31:0] acc_in,
    input  wire        [15:0] m0_in,
    input  wire        [4:0]  shift_in,
    output reg                valid_out,
    output reg         [7:0]  y_out
);
    wire signed [63:0] acc_ext     = {{32{acc_in[31]}}, acc_in};
    wire signed [63:0] m0_ext      = {48'd0, m0_in};
    wire signed [63:0] prod        = acc_ext * m0_ext;
    wire signed [63:0] round_const = (shift_in == 5'd0) ? 64'sd0 : (64'sd1 <<< (shift_in - 5'd1));
    wire signed [63:0] sum_round   = prod + round_const;
    wire signed [63:0] shifted     = sum_round >>> shift_in;

    reg [7:0] clamped;
    always @(*) begin
        if (shifted <= 64'sd0) begin
            clamped = 8'd0;
        end else if (shifted >= 64'sd255) begin
            clamped = 8'd255;
        end else begin
            clamped = shifted[7:0];
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            y_out     <= 8'd0;
        end else begin
            valid_out <= valid_in;
            if (valid_in) begin
                y_out <= clamped;
            end
        end
    end
endmodule

`default_nettype wire
