// Top-level TinyCNN INT8 Accelerator (9 I/O pins)
`default_nettype none

module cnn_top #(
    parameter integer CLKS_PER_BIT = 434,
    parameter W_CONV1_FILE         = "export/w_conv1.mem",
    parameter W_CONV2_FILE         = "export/w_conv2.mem",
    parameter W_FC_FILE            = "export/w_fc.mem",
    parameter B_ALL_FILE           = "export/b_all.mem"
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       uart_rx,
    output wire       uart_tx,
    output wire       led_done,
    output wire [3:0] led_class
);
    // UART signals
    wire       rx_valid;
    wire [7:0] rx_data;
    wire       tx_start;
    wire [7:0] tx_data;
    wire       tx_busy;
    wire       tx_done;

    // Memory signals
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

    wire        [11:0] rom_w_addr;
    wire signed [7:0]  rom_w_data;
    wire        [4:0]  rom_b_addr;
    wire signed [31:0] rom_b_data;

    // Datapath control & outputs
    wire               mac_clear_bias;
    wire               mac_acc_en;
    wire        [1:0]  act_sel;
    wire signed [31:0] mac_acc;

    wire               req_valid_in;
    wire        [15:0] req_m0;
    wire        [4:0]  req_shift;
    wire               req_valid_out;
    wire        [7:0]  req_y_out;

    wire               am_clear;
    wire               am_valid_in;
    wire        [3:0]  am_idx_in;
    wire signed [31:0] am_logit_in;
    wire        [3:0]  am_best_idx;
    wire signed [31:0] am_best_val;

    reg [7:0] act_mux;
    always @(*) begin
        case (act_sel)
            2'd0:    act_mux = ram_in_dout;
            2'd1:    act_mux = ram_l1_dout;
            2'd2:    act_mux = ram_l2_dout;
            default: act_mux = 8'd0;
        endcase
    end

    uart_rx #(
        .CLKS_PER_BIT (CLKS_PER_BIT)
    ) u_uart_rx (
        .clk      (clk),
        .rst_n    (rst_n),
        .rx       (uart_rx),
        .rx_valid (rx_valid),
        .rx_data  (rx_data)
    );

    uart_tx #(
        .CLKS_PER_BIT (CLKS_PER_BIT)
    ) u_uart_tx (
        .clk      (clk),
        .rst_n    (rst_n),
        .tx_start (tx_start),
        .tx_data  (tx_data),
        .tx       (uart_tx),
        .tx_busy  (tx_busy),
        .tx_done  (tx_done)
    );

    ram_sp #(
        .ADDR_W (10),
        .DEPTH  (784)
    ) u_ram_in (
        .clk  (clk),
        .we   (ram_in_we),
        .addr (ram_in_addr),
        .din  (ram_in_din),
        .dout (ram_in_dout)
    );

    ram_sp #(
        .ADDR_W (10),
        .DEPTH  (676)
    ) u_ram_l1 (
        .clk  (clk),
        .we   (ram_l1_we),
        .addr (ram_l1_addr),
        .din  (ram_l1_din),
        .dout (ram_l1_dout)
    );

    ram_sp #(
        .ADDR_W (8),
        .DEPTH  (200)
    ) u_ram_l2 (
        .clk  (clk),
        .we   (ram_l2_we),
        .addr (ram_l2_addr),
        .din  (ram_l2_din),
        .dout (ram_l2_dout)
    );

    rom_w #(
        .W_CONV1_FILE (W_CONV1_FILE),
        .W_CONV2_FILE (W_CONV2_FILE),
        .W_FC_FILE    (W_FC_FILE),
        .B_ALL_FILE   (B_ALL_FILE)
    ) u_rom_w (
        .clk    (clk),
        .w_addr (rom_w_addr),
        .w_data (rom_w_data),
        .b_addr (rom_b_addr),
        .b_data (rom_b_data)
    );

    mac_unit u_mac_unit (
        .clk        (clk),
        .rst_n      (rst_n),
        .clear_bias (mac_clear_bias),
        .acc_en     (mac_acc_en),
        .bias_in    (rom_b_data),
        .a_in       (act_mux),
        .w_in       (rom_w_data),
        .acc        (mac_acc)
    );

    requant u_requant (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_in  (req_valid_in),
        .acc_in    (mac_acc),
        .m0_in     (req_m0),
        .shift_in  (req_shift),
        .valid_out (req_valid_out),
        .y_out     (req_y_out)
    );

    argmax u_argmax (
        .clk      (clk),
        .rst_n    (rst_n),
        .clear    (am_clear),
        .valid_in (am_valid_in),
        .idx_in   (am_idx_in),
        .logit_in (am_logit_in),
        .best_idx (am_best_idx),
        .best_val (am_best_val)
    );

    ctrl_fsm u_ctrl_fsm (
        .clk            (clk),
        .rst_n          (rst_n),
        .uart_rx_valid  (rx_valid),
        .uart_rx_data   (rx_data),
        .uart_tx_start  (tx_start),
        .uart_tx_data   (tx_data),
        .uart_tx_busy   (tx_busy),
        .ram_in_we      (ram_in_we),
        .ram_in_addr    (ram_in_addr),
        .ram_in_din     (ram_in_din),
        .ram_l1_we      (ram_l1_we),
        .ram_l1_addr    (ram_l1_addr),
        .ram_l1_din     (ram_l1_din),
        .ram_l2_we      (ram_l2_we),
        .ram_l2_addr    (ram_l2_addr),
        .ram_l2_din     (ram_l2_din),
        .rom_w_addr     (rom_w_addr),
        .rom_b_addr     (rom_b_addr),
        .mac_clear_bias (mac_clear_bias),
        .mac_acc_en     (mac_acc_en),
        .act_sel        (act_sel),
        .mac_acc        (mac_acc),
        .req_valid_in   (req_valid_in),
        .req_m0         (req_m0),
        .req_shift      (req_shift),
        .req_valid_out  (req_valid_out),
        .req_y_out      (req_y_out),
        .am_clear       (am_clear),
        .am_valid_in    (am_valid_in),
        .am_idx_in      (am_idx_in),
        .am_logit_in    (am_logit_in),
        .am_best_idx    (am_best_idx),
        .led_done       (led_done),
        .led_class      (led_class)
    );
endmodule

`default_nettype wire
