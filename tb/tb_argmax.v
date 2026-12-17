// Unit testbench for argmax (negative logits and tie-breaking)
`timescale 1ns/1ps
`default_nettype none

module tb_argmax;
    reg               clk = 1'b0;
    reg               rst_n = 1'b0;
    reg               clear = 1'b0;
    reg               valid_in = 1'b0;
    reg        [3:0]  idx_in = 4'd0;
    reg signed [31:0] logit_in = 32'sd0;
    wire       [3:0]  best_idx;
    wire signed [31:0] best_val;

    argmax dut (
        .clk      (clk),
        .rst_n    (rst_n),
        .clear    (clear),
        .valid_in (valid_in),
        .idx_in   (idx_in),
        .logit_in (logit_in),
        .best_idx (best_idx),
        .best_val (best_val)
    );

    always #10 clk = ~clk;

    task push_logit(input [3:0] idx, input signed [31:0] val);
        begin
            @(negedge clk);
            valid_in = 1'b1;
            idx_in   = idx;
            logit_in = val;
            @(posedge clk);
        end
    endtask

    integer i;
    initial begin
        rst_n = 1'b0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        // Case 1: all negative, tie between index 2 and index 7 -> must pick 2
        @(negedge clk);
        clear = 1'b1;
        @(posedge clk);
        @(negedge clk);
        clear = 1'b0;

        for (i = 0; i < 10; i = i + 1) begin
            if (i == 2 || i == 7)
                push_logit(i[3:0], -32'sd50);
            else
                push_logit(i[3:0], -32'sd100 - i);
        end
        @(negedge clk);
        valid_in = 1'b0;
        if (best_idx !== 4'd2 || best_val !== -32'sd50) begin
            $display("FAIL [tb_argmax tie]: idx=%0d val=%0d", best_idx, best_val);
            $fatal(1);
        end

        // Case 2: class 9 wins
        @(negedge clk);
        clear = 1'b1;
        @(posedge clk);
        @(negedge clk);
        clear = 1'b0;
        for (i = 0; i < 10; i = i + 1) begin
            push_logit(i[3:0], i * 100 - 500);
        end
        @(negedge clk);
        valid_in = 1'b0;
        if (best_idx !== 4'd9 || best_val !== 32'sd400) begin
            $display("FAIL [tb_argmax max]: idx=%0d val=%0d", best_idx, best_val);
            $fatal(1);
        end

        $display("PASS: tb_argmax");
        $finish;
    end
endmodule

`default_nettype wire
