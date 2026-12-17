// Unit testbench for mac_unit
`timescale 1ns/1ps
`default_nettype none

module tb_mac;
    reg               clk = 1'b0;
    reg               rst_n = 1'b0;
    reg               clear_bias = 1'b0;
    reg               acc_en = 1'b0;
    reg signed [31:0] bias_in = 32'sd0;
    reg        [7:0]  a_in = 8'd0;
    reg signed [7:0]  w_in = 8'sd0;
    wire signed [31:0] acc;

    mac_unit dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .clear_bias (clear_bias),
        .acc_en     (acc_en),
        .bias_in    (bias_in),
        .a_in       (a_in),
        .w_in       (w_in),
        .acc        (acc)
    );

    always #10 clk = ~clk;

    task check_acc(input signed [31:0] exp_val, input [127:0] tag);
        begin
            if (acc !== exp_val) begin
                $display("FAIL [tb_mac %s]: got %0d, expected %0d", tag, acc, exp_val);
                $fatal(1);
            end
        end
    endtask

    initial begin
        rst_n = 1'b0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);
        check_acc(32'sd0, "reset");

        // Load negative bias and accumulate unsigned 255 * signed -128
        @(negedge clk);
        clear_bias = 1'b1;
        bias_in    = -32'sd1000;
        @(posedge clk);
        #1 check_acc(-32'sd1000, "load_bias");

        @(negedge clk);
        clear_bias = 1'b0;
        acc_en     = 1'b1;
        a_in       = 8'd255;
        w_in       = -8'sd128;
        @(posedge clk);
        #1 check_acc(-32'sd33640, "max_neg_prod");

        // Accumulate 255 * 127
        @(negedge clk);
        a_in = 8'd255;
        w_in = 8'sd127;
        @(posedge clk);
        #1 check_acc(-32'sd1255, "max_pos_prod");

        $display("PASS: tb_mac");
        $finish;
    end
endmodule

`default_nettype wire
