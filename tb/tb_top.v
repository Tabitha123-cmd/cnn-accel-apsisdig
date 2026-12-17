// Full-system UART testbench verifying all 113 test vectors, mid-layer RAMs,
// 10 int32 logits, cycle count, and back-to-back inference without reset.
`timescale 1ns/1ps
`default_nettype none

module tb_top;
    localparam integer CLKS_PER_BIT = 4;
    localparam integer NUM_TV       = 113;

    reg        clk = 1'b0;
    reg        rst_n = 1'b0;
    reg        uart_rx_pin = 1'b1;
    wire       uart_tx_pin;
    wire       led_done;
    wire [3:0] led_class;

    cnn_top #(
        .CLKS_PER_BIT (CLKS_PER_BIT),
        .W_CONV1_FILE ("export/w_conv1.mem"),
        .W_CONV2_FILE ("export/w_conv2.mem"),
        .W_FC_FILE    ("export/w_fc.mem"),
        .B_ALL_FILE   ("export/b_all.mem")
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .uart_rx   (uart_rx_pin),
        .uart_tx   (uart_tx_pin),
        .led_done  (led_done),
        .led_class (led_class)
    );

    always #10 clk = ~clk;

    // Bit-bang UART byte into uart_rx_pin (8N1 LSB first)
    task send_uart_byte(input [7:0] data);
        integer b;
        begin
            // Start bit
            uart_rx_pin = 1'b0;
            repeat (CLKS_PER_BIT) @(posedge clk);
            // 8 data bits
            for (b = 0; b < 8; b = b + 1) begin
                uart_rx_pin = data[b];
                repeat (CLKS_PER_BIT) @(posedge clk);
            end
            // Stop bit
            uart_rx_pin = 1'b1;
            repeat (CLKS_PER_BIT) @(posedge clk);
        end
    endtask

    // Receive UART byte from uart_tx_pin (8N1 LSB first)
    task recv_uart_byte(output [7:0] data);
        integer b;
        integer timeout;
        begin
            timeout = 0;
            while (uart_tx_pin !== 1'b0 && timeout < 200000) begin
                @(posedge clk);
                timeout = timeout + 1;
            end
            if (uart_tx_pin !== 1'b0) begin
                $display("FAIL: Timeout waiting for UART TX start bit");
                $fatal(1);
            end
            // Move to middle of start bit, then step 1 bit per sample
            repeat (CLKS_PER_BIT / 2) @(posedge clk);
            for (b = 0; b < 8; b = b + 1) begin
                repeat (CLKS_PER_BIT) @(posedge clk);
                data[b] = uart_tx_pin;
            end
            repeat (CLKS_PER_BIT) @(posedge clk);
            if (uart_tx_pin !== 1'b1) begin
                $display("FAIL: UART TX framing error (stop bit != 1)");
                $fatal(1);
            end
        end
    endtask

    reg [7:0]         tv_in  [0:783];
    reg [7:0]         tv_mid [0:875];
    integer           exp_fd;
    integer           exp_class;
    reg signed [31:0] exp_logits [0:9];

    reg [8*64-1:0] fn_in;
    reg [8*64-1:0] fn_mid;
    reg [8*64-1:0] fn_exp;

    integer tv_id;
    integer i;
    integer scan_rc;
    integer cyc_start;
    integer cyc_end;
    integer infer_cycles;
    integer total_cycles;
    reg [7:0] rx_reply;
    integer pass_cnt;

    always @(posedge clk) begin
        if (!rst_n)
            total_cycles <= 0;
        else
            total_cycles <= total_cycles + 1;
    end

    reg [7:0] d2, d1, d0;

    task run_one_tv(input integer id, input integer check_mid_and_logits);
        begin
            d2 = "0" + (id / 100);
            d1 = "0" + ((id / 10) % 10);
            d0 = "0" + (id % 10);
            $sformat(fn_in,  "export/tv_in_%c%c%c.mem",  d2, d1, d0);
            $sformat(fn_mid, "export/tv_mid_%c%c%c.mem", d2, d1, d0);
            $sformat(fn_exp, "export/tv_exp_%c%c%c.txt", d2, d1, d0);

            $readmemh(fn_in, tv_in);
            $readmemh(fn_mid, tv_mid);

            exp_fd = $fopen(fn_exp, "r");
            if (exp_fd == 0) begin
                $display("FAIL: Cannot open %0s", fn_exp);
                $fatal(1);
            end
            scan_rc = $fscanf(exp_fd, "%d\n", exp_class);
            for (i = 0; i < 10; i = i + 1) begin
                scan_rc = $fscanf(exp_fd, "%d\n", exp_logits[i]);
            end
            $fclose(exp_fd);

            // Send 0xA5 header + 784 pixel bytes
            send_uart_byte(8'hA5);
            for (i = 0; i < 784; i = i + 1) begin
                send_uart_byte(tv_in[i]);
            end
            cyc_start = total_cycles;

            // Wait for led_done & UART TX reply
            recv_uart_byte(rx_reply);
            cyc_end = total_cycles;
            infer_cycles = cyc_end - cyc_start;

            if (led_done !== 1'b1) begin
                $display("FAIL [TV %03d]: led_done=%b expected 1", id, led_done);
                $fatal(1);
            end
            if (led_class !== exp_class[3:0] || rx_reply !== exp_class[7:0]) begin
                $display("FAIL [TV %03d]: class mismatch! led_class=%0d uart_tx=%0d exp=%0d",
                         id, led_class, rx_reply, exp_class);
                $fatal(1);
            end

`ifndef GATE_LEVEL
            if (check_mid_and_logits) begin
                for (i = 0; i < 676; i = i + 1) begin
                    if (dut.u_ram_l1.mem[i] !== tv_mid[i]) begin
                        $display("FAIL [TV %03d]: ram_l1[%0d]=0x%02x exp=0x%02x",
                                 id, i, dut.u_ram_l1.mem[i], tv_mid[i]);
                        $fatal(1);
                    end
                end
                for (i = 0; i < 200; i = i + 1) begin
                    if (dut.u_ram_l2.mem[i] !== tv_mid[676 + i]) begin
                        $display("FAIL [TV %03d]: ram_l2[%0d]=0x%02x exp=0x%02x",
                                 id, i, dut.u_ram_l2.mem[i], tv_mid[676 + i]);
                        $fatal(1);
                    end
                end
                for (i = 0; i < 10; i = i + 1) begin
                    if (dut.u_ctrl_fsm.logit[i] !== exp_logits[i]) begin
                        $display("FAIL [TV %03d]: logit[%0d]=%0d exp=%0d",
                                 id, i, dut.u_ctrl_fsm.logit[i], exp_logits[i]);
                        $fatal(1);
                    end
                end
            end
`endif
            pass_cnt = pass_cnt + 1;
            if (id < 3 || id >= 110) begin
                $display("PASS [TV %03d]: class=%0d (cycles incl UART TX = %0d)",
                         id, rx_reply, infer_cycles);
            end
        end
    endtask

    initial begin
        pass_cnt = 0;
        rst_n = 1'b0;
        uart_rx_pin = 1'b1;
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (10) @(posedge clk);

        // Run all 113 test vectors back-to-back WITHOUT asserting rst_n between them
        for (tv_id = 0; tv_id < NUM_TV; tv_id = tv_id + 1) begin
            run_one_tv(tv_id, 1);
        end

        $display("==========================================");
        $display("ALL PASS: %0d / %0d test vectors bit-identical!", pass_cnt, NUM_TV);
        $display("==========================================");
        $finish;
    end
endmodule

`default_nettype wire
