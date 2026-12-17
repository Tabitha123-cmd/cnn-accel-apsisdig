// Unit testbench for uart_tx + uart_rx loopback with CLKS_PER_BIT = 4
`timescale 1ns/1ps
`default_nettype none

module tb_uart;
    localparam integer CLKS_PER_BIT = 4;

    reg        clk = 1'b0;
    reg        rst_n = 1'b0;
    reg        tx_start = 1'b0;
    reg  [7:0] tx_data = 8'd0;
    wire       uart_line;
    wire       tx_busy;
    wire       tx_done;
    wire       rx_valid;
    wire [7:0] rx_data;

    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk      (clk),
        .rst_n    (rst_n),
        .tx_start (tx_start),
        .tx_data  (tx_data),
        .tx       (uart_line),
        .tx_busy  (tx_busy),
        .tx_done  (tx_done)
    );

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk      (clk),
        .rst_n    (rst_n),
        .rx       (uart_line),
        .rx_valid (rx_valid),
        .rx_data  (rx_data)
    );

    always #10 clk = ~clk;

    task send_and_check(input [7:0] b);
        integer guard;
        begin
            @(negedge clk);
            tx_data  = b;
            tx_start = 1'b1;
            @(posedge clk);
            @(negedge clk);
            tx_start = 1'b0;

            guard = 0;
            while (rx_valid !== 1'b1 && guard < 200) begin
                @(posedge clk);
                guard = guard + 1;
            end
            if (rx_valid !== 1'b1 || rx_data !== b) begin
                $display("FAIL [tb_uart]: sent 0x%02x, got 0x%02x (valid=%b)", b, rx_data, rx_valid);
                $fatal(1);
            end
            while (tx_busy === 1'b1) @(posedge clk);
        end
    endtask

    initial begin
        rst_n = 1'b0;
        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        send_and_check(8'hA5);
        send_and_check(8'h00);
        send_and_check(8'hFF);
        send_and_check(8'h3C);

        $display("PASS: tb_uart");
        $finish;
    end
endmodule

`default_nettype wire
