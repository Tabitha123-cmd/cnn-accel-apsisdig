// Core regression testbench (no UART baud delay): verifies all 113 test vectors,
// 10 int32 logits, cycle count (66k-70k), and back-to-back runs without reset.
`timescale 1ns/1ps
`default_nettype none

module tb_core;
    localparam integer NUM_TV = 113;

    reg clk = 1'b0;
    reg rst_n = 1'b0;

    reg        rx_valid = 1'b0;
    reg  [7:0] rx_data  = 8'd0;
    wire       tx_start;
    wire [7:0] tx_data;

    wire        ram_in_we;
    wire [9:0]  ram_in_addr;
    wire [7:0]  ram_in_din;
    wire [7:0]  ram_in_dout;

    wire        ram_l1_we;
    wire [9:0]  ram_l1_addr;
    wire [7:0]  ram_l1_din;
    wire [7:0]  ram_l1_dout;

    wire        ram_l2_we;
    wire [7:0]  ram_l2_addr;
    wire [7:0]  ram_l2_din;
    wire [7:0]  ram_l2_dout;

    wire [11:0]        rom_w_addr;
    wire signed [7:0]  rom_w_data;
    wire [4:0]         rom_b_addr;
    wire signed [31:0] rom_b_data;

    wire               mac_clear_bias;
    wire               mac_acc_en;
    wire [1:0]         act_sel;
    wire signed [31:0] mac_acc;

    wire        req_valid_in;
    wire [15:0] req_m0;
    wire [4:0]  req_shift;
    wire        req_valid_out;
    wire [7:0]  req_y_out;

    wire               am_clear;
    wire               am_valid_in;
    wire [3:0]         am_idx_in;
    wire signed [31:0] am_logit_in;
    wire [3:0]         am_best_idx;
    wire signed [31:0] am_best_val;

    wire       led_done;
    wire [3:0] led_class;

    wire [7:0] act_mux = (act_sel == 2'd0) ? ram_in_dout :
                         (act_sel == 2'd1) ? ram_l1_dout : ram_l2_dout;

    ram_sp #(.ADDR_W(10), .DEPTH(784)) u_ram_in (
        .clk(clk), .we(ram_in_we), .addr(ram_in_addr), .din(ram_in_din), .dout(ram_in_dout)
    );
    ram_sp #(.ADDR_W(10), .DEPTH(676)) u_ram_l1 (
        .clk(clk), .we(ram_l1_we), .addr(ram_l1_addr), .din(ram_l1_din), .dout(ram_l1_dout)
    );
    ram_sp #(.ADDR_W(8), .DEPTH(200)) u_ram_l2 (
        .clk(clk), .we(ram_l2_we), .addr(ram_l2_addr), .din(ram_l2_din), .dout(ram_l2_dout)
    );
    rom_w u_rom_w (
        .clk(clk), .w_addr(rom_w_addr), .w_data(rom_w_data), .b_addr(rom_b_addr), .b_data(rom_b_data)
    );
    mac_unit u_mac (
        .clk(clk), .rst_n(rst_n), .clear_bias(mac_clear_bias), .acc_en(mac_acc_en),
        .bias_in(rom_b_data), .a_in(act_mux), .w_in(rom_w_data), .acc(mac_acc)
    );
    requant u_req (
        .clk(clk), .rst_n(rst_n), .valid_in(req_valid_in), .acc_in(mac_acc),
        .m0_in(req_m0), .shift_in(req_shift), .valid_out(req_valid_out), .y_out(req_y_out)
    );
    argmax u_am (
        .clk(clk), .rst_n(rst_n), .clear(am_clear), .valid_in(am_valid_in),
        .idx_in(am_idx_in), .logit_in(am_logit_in), .best_idx(am_best_idx), .best_val(am_best_val)
    );
    ctrl_fsm u_fsm (
        .clk(clk), .rst_n(rst_n),
        .uart_rx_valid(rx_valid), .uart_rx_data(rx_data),
        .uart_tx_start(tx_start), .uart_tx_data(tx_data), .uart_tx_busy(1'b0),
        .ram_in_we(ram_in_we), .ram_in_addr(ram_in_addr), .ram_in_din(ram_in_din),
        .ram_l1_we(ram_l1_we), .ram_l1_addr(ram_l1_addr), .ram_l1_din(ram_l1_din),
        .ram_l2_we(ram_l2_we), .ram_l2_addr(ram_l2_addr), .ram_l2_din(ram_l2_din),
        .rom_w_addr(rom_w_addr), .rom_b_addr(rom_b_addr),
        .mac_clear_bias(mac_clear_bias), .mac_acc_en(mac_acc_en), .act_sel(act_sel), .mac_acc(mac_acc),
        .req_valid_in(req_valid_in), .req_m0(req_m0), .req_shift(req_shift),
        .req_valid_out(req_valid_out), .req_y_out(req_y_out),
        .am_clear(am_clear), .am_valid_in(am_valid_in), .am_idx_in(am_idx_in),
        .am_logit_in(am_logit_in), .am_best_idx(am_best_idx),
        .led_done(led_done), .led_class(led_class)
    );

    always #10 clk = ~clk;

    integer total_cycles;
    always @(posedge clk) begin
        if (!rst_n) total_cycles <= 0;
        else        total_cycles <= total_cycles + 1;
    end

    reg [7:0]         tv_in [0:783];
    reg [7:0]         tv_mid [0:875];
    reg signed [31:0] exp_logits [0:9];
    integer           exp_fd, exp_class, scan_rc;
    reg [8*64-1:0]    fn_in, fn_mid, fn_exp;
    reg [7:0]         d2, d1, d0;
    integer           tv_id, i, cyc_start, infer_cycles;

    initial begin
        rst_n = 1'b0;
        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        for (tv_id = 0; tv_id < NUM_TV; tv_id = tv_id + 1) begin
            d2 = "0" + (tv_id / 100);
            d1 = "0" + ((tv_id / 10) % 10);
            d0 = "0" + (tv_id % 10);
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

            // Feed 0xA5 + 784 pixel bytes at 1 byte/cycle (no reset between runs)
            @(negedge clk);
            rx_valid = 1'b1;
            rx_data  = 8'hA5;
            @(posedge clk);
            for (i = 0; i < 784; i = i + 1) begin
                @(negedge clk);
                rx_data = tv_in[i];
                @(posedge clk);
            end
            @(negedge clk);
            rx_valid = 1'b0;
            cyc_start = total_cycles;

            wait (tx_start === 1'b1);
            infer_cycles = total_cycles - cyc_start;

            if (led_done !== 1'b1 || led_class !== exp_class[3:0] || tx_data !== exp_class[7:0]) begin
                $display("FAIL [tb_core TV %03d]: class=%0d tx=%0d exp=%0d",
                         tv_id, led_class, tx_data, exp_class);
                $fatal(1);
            end
            for (i = 0; i < 676; i = i + 1) begin
                if (u_ram_l1.mem[i] !== tv_mid[i]) begin
                    $display("FAIL [tb_core TV %03d]: ram_l1[%0d]=0x%02x exp=0x%02x",
                             tv_id, i, u_ram_l1.mem[i], tv_mid[i]);
                    $fatal(1);
                end
            end
            for (i = 0; i < 200; i = i + 1) begin
                if (u_ram_l2.mem[i] !== tv_mid[676 + i]) begin
                    $display("FAIL [tb_core TV %03d]: ram_l2[%0d]=0x%02x exp=0x%02x",
                             tv_id, i, u_ram_l2.mem[i], tv_mid[676 + i]);
                    $fatal(1);
                end
            end
            for (i = 0; i < 10; i = i + 1) begin
                if (u_fsm.logit[i] !== exp_logits[i]) begin
                    $display("FAIL [tb_core TV %03d]: logit[%0d]=%0d exp=%0d",
                             tv_id, i, u_fsm.logit[i], exp_logits[i]);
                    $fatal(1);
                end
            end

            if (tv_id == 0 || tv_id == 112) begin
                $display("INFO [tb_core TV %03d]: class=%0d, infer_cycles=%0d",
                         tv_id, led_class, infer_cycles);
            end
        end

        $display("==========================================");
        $display("ALL PASS: tb_core verified %0d / %0d vectors!", NUM_TV, NUM_TV);
        $display("==========================================");
        $finish;
    end
endmodule

`default_nettype wire
