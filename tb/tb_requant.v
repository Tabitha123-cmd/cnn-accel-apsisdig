// Unit testbench for requant (round-half-up, negative acc, saturation)
`timescale 1ns/1ps
`default_nettype none

module tb_requant;
    reg               clk = 1'b0;
    reg               rst_n = 1'b0;
    reg               valid_in = 1'b0;
    reg signed [31:0] acc_in = 32'sd0;
    reg        [15:0] m0_in = 16'd0;
    reg        [4:0]  shift_in = 5'd1;
    wire              valid_out;
    wire       [7:0]  y_out;

    requant dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_in  (valid_in),
        .acc_in    (acc_in),
        .m0_in     (m0_in),
        .shift_in  (shift_in),
        .valid_out (valid_out),
        .y_out     (y_out)
    );

    always #10 clk = ~clk;

    task run_vec(
        input signed [31:0] acc_v,
        input        [15:0] m0_v,
        input        [4:0]  sh_v,
        input        [7:0]  exp_y
    );
        begin
            @(negedge clk);
            valid_in = 1'b1;
            acc_in   = acc_v;
            m0_in    = m0_v;
            shift_in = sh_v;
            @(posedge clk);
            @(negedge clk);
            valid_in = 1'b0;
            if (valid_out !== 1'b1 || y_out !== exp_y) begin
                $display("FAIL [tb_requant]: acc=%0d m0=%0d sh=%0d -> got y=%0d (valid=%b), exp=%0d",
                         acc_v, m0_v, sh_v, y_out, valid_out, exp_y);
                $fatal(1);
            end
        end
    endtask

    initial begin
        rst_n = 1'b0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        // Exact half-up: (1 * 1 + 2^0) >>> 1 = 1
        run_vec(32'sd1, 16'd1, 5'd1, 8'd1);
        // Half-up rounding: (3 * 1 + 2) >>> 2 = 1
        run_vec(32'sd3, 16'd1, 5'd2, 8'd1);
        // Negative accumulator -> ReLU clamps to 0
        run_vec(-32'sd50000, 16'd37968, 5'd24, 8'd0);
        // Saturation above 255
        run_vec(32'sd2000000, 16'd60514, 5'd24, 8'd255);
        // Realistic value: (100000 * 37968 + 2^23) >>> 24 = 226
        run_vec(32'sd100000, 16'd37968, 5'd24, 8'd226);

        $display("PASS: tb_requant");
        $finish;
    end
endmodule

`default_nettype wire
