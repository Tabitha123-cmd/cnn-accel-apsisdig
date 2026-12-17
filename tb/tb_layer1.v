// Layer 1 verification testbench: verifies ram_l1 (676 bytes) against tv_mid_NNN.mem[0:675]
`timescale 1ns/1ps
`default_nettype none

module tb_layer1;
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

    wire [11:0]       rom_w_addr;
    wire signed [7:0] rom_w_data;
    wire [4:0]        rom_b_addr;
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

    reg [7:0] tv_in  [0:783];
    reg [7:0] tv_mid [0:875];
    integer i;

    initial begin
        $readmemh("export/tv_in_000.mem", tv_in);
        $readmemh("export/tv_mid_000.mem", tv_mid);

        rst_n = 1'b0;
        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        // Inject 0xA5 + 784 pixels at 1 byte/cycle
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

        // Wait until FSM completes Layer 1 and switches act_sel to 2'd1 (L2),
        // then wait 2 clock cycles for the final ram_l1_we write to commit.
        wait (act_sel === 2'd1);
        repeat (2) @(posedge clk);

        for (i = 0; i < 676; i = i + 1) begin
            if (u_ram_l1.mem[i] !== tv_mid[i]) begin
                $display("FAIL [tb_layer1]: ram_l1[%0d]=0x%02x exp=0x%02x",
                         i, u_ram_l1.mem[i], tv_mid[i]);
                $fatal(1);
            end
        end

        $display("PASS: tb_layer1 (676 bytes exact match)");
        $finish;
    end
endmodule

`default_nettype wire
