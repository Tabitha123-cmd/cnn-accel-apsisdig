// Global FSM & Address Generator for TinyCNN INT8 Accelerator
// States: IDLE -> LOAD -> L1 -> L2 -> FC -> ARGMAX -> SEND -> IDLE
`default_nettype none

module ctrl_fsm (
    input  wire               clk,
    input  wire               rst_n,

    // UART interface
    input  wire               uart_rx_valid,
    input  wire        [7:0]  uart_rx_data,
    output reg                uart_tx_start,
    output reg         [7:0]  uart_tx_data,
    input  wire               uart_tx_busy,

    // Activation RAMs
    output reg                ram_in_we,
    output reg         [9:0]  ram_in_addr,
    output reg         [7:0]  ram_in_din,

    output reg                ram_l1_we,
    output reg         [9:0]  ram_l1_addr,
    output reg         [7:0]  ram_l1_din,

    output reg                ram_l2_we,
    output reg         [7:0]  ram_l2_addr,
    output reg         [7:0]  ram_l2_din,

    // Weight & Bias ROMs
    output reg         [11:0] rom_w_addr,
    output reg         [4:0]  rom_b_addr,

    // MAC unit control
    output reg                mac_clear_bias,
    output reg                mac_acc_en,
    output reg         [1:0]  act_sel,       // 0: ram_in, 1: ram_l1, 2: ram_l2
    input  wire signed [31:0] mac_acc,

    // Requantization unit control
    output reg                req_valid_in,
    output reg         [15:0] req_m0,
    output reg         [4:0]  req_shift,
    input  wire               req_valid_out,
    input  wire        [7:0]  req_y_out,

    // Argmax unit control
    output reg                am_clear,
    output reg                am_valid_in,
    output reg         [3:0]  am_idx_in,
    output reg  signed [31:0] am_logit_in,
    input  wire        [3:0]  am_best_idx,

    // Status LEDs
    output reg                led_done,
    output reg         [3:0]  led_class
);
    `include "params.vh"

    // Macro FSM states
    localparam [2:0]
        S_IDLE   = 3'd0,
        S_LOAD   = 3'd1,
        S_L1     = 3'd2,
        S_L2     = 3'd3,
        S_FC     = 3'd4,
        S_ARGMAX = 3'd5,
        S_SEND   = 3'd6;

    // Micro-FSM phases within L1 / L2 / FC
    localparam [2:0]
        P_WAIT_BIAS = 3'd0,
        P_MAC_LOOP  = 3'd1,
        P_MAC_PIPE1 = 3'd2,
        P_MAC_PIPE2 = 3'd3,
        P_REQ_WAIT  = 3'd4,
        P_POOL_UPD  = 3'd5,
        P_FC_STORE  = 3'd6;

    reg [2:0] state;
    reg [2:0] phase;

    // Load counter
    reg [9:0] load_cnt;

    // Layer loop indices
    reg [3:0] oc;
    reg [3:0] py;
    reg [3:0] px;
    reg       dy;
    reg       dx;
    reg [1:0] ic;
    reg [1:0] ky;
    reg [1:0] kx;
    reg [7:0] fc_idx;

    reg [7:0] best_pool;

    // 10 int32 FC output logits (exposed by name for RTL verification)
    reg signed [31:0] logit [0:9];

    // Argmax scan counter
    reg [3:0] am_cnt;

    // Combinational address helpers
    wire [4:0] l1_in_y = ({1'b0, py} << 1) + {4'd0, dy} + {3'd0, ky};
    wire [4:0] l1_in_x = ({1'b0, px} << 1) + {4'd0, dx} + {3'd0, kx};
    wire [9:0] l1_act_addr = ({5'd0, l1_in_y} * 10'd28) + {5'd0, l1_in_x};
    wire [11:0] l1_w_addr  = ({8'd0, oc} * 12'd9) + ({10'd0, ky} * 12'd3) + {10'd0, kx};
    wire [9:0] l1_out_addr = ({6'd0, oc} * 10'd169) + ({6'd0, py} * 10'd13) + {6'd0, px};

    wire [3:0] l2_in_y = (py << 1) + {3'd0, dy} + {2'd0, ky};
    wire [3:0] l2_in_x = (px << 1) + {3'd0, dx} + {2'd0, kx};
    wire [9:0] l2_act_addr = ({8'd0, ic} * 10'd169) + ({6'd0, l2_in_y} * 10'd13) + {6'd0, l2_in_x};
    wire [11:0] l2_w_addr  = 12'd36
                           + (({8'd0, oc} * 12'd36)
                           + ({10'd0, ic} * 12'd9)
                           + ({10'd0, ky} * 12'd3)
                           + {10'd0, kx});
    wire [7:0] l2_out_addr = ({4'd0, oc} * 8'd25) + ({4'd0, py} * 8'd5) + {4'd0, px};

    wire [11:0] fc_w_addr  = 12'd324 + ({8'd0, oc} * 12'd200) + {4'd0, fc_idx};

    wire [7:0] pool_next_best = (req_y_out > best_pool) ? req_y_out : best_pool;

    integer k;

    always @(posedge clk) begin
        if (!rst_n) begin
            state          <= S_IDLE;
            phase          <= P_WAIT_BIAS;
            load_cnt       <= 10'd0;
            oc             <= 4'd0;
            py             <= 4'd0;
            px             <= 4'd0;
            dy             <= 1'b0;
            dx             <= 1'b0;
            ic             <= 2'd0;
            ky             <= 2'd0;
            kx             <= 2'd0;
            fc_idx         <= 8'd0;
            best_pool      <= 8'd0;
            am_cnt         <= 4'd0;

            uart_tx_start  <= 1'b0;
            uart_tx_data   <= 8'd0;
            ram_in_we      <= 1'b0;
            ram_in_addr    <= 10'd0;
            ram_in_din     <= 8'd0;
            ram_l1_we      <= 1'b0;
            ram_l1_addr    <= 10'd0;
            ram_l1_din     <= 8'd0;
            ram_l2_we      <= 1'b0;
            ram_l2_addr    <= 8'd0;
            ram_l2_din     <= 8'd0;
            rom_w_addr     <= 12'd0;
            rom_b_addr     <= 5'd0;
            mac_clear_bias <= 1'b0;
            mac_acc_en     <= 1'b0;
            act_sel        <= 2'd0;
            req_valid_in   <= 1'b0;
            req_m0         <= 16'd0;
            req_shift      <= 5'd1;
            am_clear       <= 1'b0;
            am_valid_in    <= 1'b0;
            am_idx_in      <= 4'd0;
            am_logit_in    <= 32'sd0;
            led_done       <= 1'b0;
            led_class      <= 4'd0;

            for (k = 0; k < 10; k = k + 1) begin
                logit[k] <= 32'sd0;
            end
        end else begin
            // Default single-cycle pulses
            uart_tx_start  <= 1'b0;
            ram_in_we      <= 1'b0;
            ram_l1_we      <= 1'b0;
            ram_l2_we      <= 1'b0;
            mac_clear_bias <= 1'b0;
            req_valid_in   <= 1'b0;
            am_clear       <= 1'b0;
            am_valid_in    <= 1'b0;

            case (state)
                // ---------------------------------------------------------
                S_IDLE: begin
                    mac_acc_en <= 1'b0;
                    if (uart_rx_valid && (uart_rx_data == 8'hA5)) begin
                        led_done <= 1'b0;
                        load_cnt <= 10'd0;
                        state    <= S_LOAD;
                    end
                end

                // ---------------------------------------------------------
                S_LOAD: begin
                    if (uart_rx_valid) begin
                        ram_in_we   <= 1'b1;
                        ram_in_addr <= load_cnt;
                        ram_in_din  <= uart_rx_data;
                        if (load_cnt == 10'd783) begin
                            load_cnt   <= 10'd0;
                            oc         <= 4'd0;
                            py         <= 4'd0;
                            px         <= 4'd0;
                            dy         <= 1'b0;
                            dx         <= 1'b0;
                            ic         <= 2'd0;
                            ky         <= 2'd0;
                            kx         <= 2'd0;
                            best_pool  <= 8'd0;
                            act_sel    <= 2'd0;
                            rom_b_addr <= 5'd0; // B_CONV1_BASE + 0
                            req_m0     <= M0_L1;
                            req_shift  <= SHIFT_L1;
                            state      <= S_L1;
                            phase      <= P_WAIT_BIAS;
                        end else begin
                            load_cnt <= load_cnt + 10'd1;
                        end
                    end
                end

                // ---------------------------------------------------------
                S_L1: begin
                    case (phase)
                        P_WAIT_BIAS: begin
                            // rom_b_addr was set previously; b_data arrives at this posedge
                            mac_clear_bias <= 1'b1;
                            ram_in_addr    <= l1_act_addr;
                            rom_w_addr     <= l1_w_addr;
                            kx             <= 2'd1;
                            ky             <= 2'd0;
                            phase          <= P_MAC_LOOP;
                        end

                        P_MAC_LOOP: begin
                            mac_acc_en  <= 1'b1;
                            ram_in_addr <= l1_act_addr;
                            rom_w_addr  <= l1_w_addr;
                            if (kx == 2'd2) begin
                                kx <= 2'd0;
                                if (ky == 2'd2) begin
                                    ky    <= 2'd0;
                                    phase <= P_MAC_PIPE1;
                                end else begin
                                    ky <= ky + 2'd1;
                                end
                            end else begin
                                kx <= kx + 2'd1;
                            end
                        end

                        P_MAC_PIPE1: begin
                            mac_acc_en <= 1'b1;
                            phase      <= P_MAC_PIPE2;
                        end

                        P_MAC_PIPE2: begin
                            mac_acc_en   <= 1'b0;
                            req_valid_in <= 1'b1;
                            phase        <= P_REQ_WAIT;
                        end

                        P_REQ_WAIT: begin
                            if (req_valid_out) begin
                                phase <= P_POOL_UPD;
                            end
                        end

                        P_POOL_UPD: begin
                            if (dy == 1'b1 && dx == 1'b1) begin
                                ram_l1_we   <= 1'b1;
                                ram_l1_addr <= l1_out_addr;
                                ram_l1_din  <= pool_next_best;
                                best_pool   <= 8'd0;
                                dy          <= 1'b0;
                                dx          <= 1'b0;
                                ky          <= 2'd0;
                                kx          <= 2'd0;

                                if (px == 4'd12) begin
                                    px <= 4'd0;
                                    if (py == 4'd12) begin
                                        py <= 4'd0;
                                        if (oc == 4'd3) begin
                                            // Transition to Layer 2
                                            oc         <= 4'd0;
                                            ic         <= 2'd0;
                                            act_sel    <= 2'd1;
                                            rom_b_addr <= 5'd4; // B_CONV2_BASE + 0
                                            req_m0     <= M0_L2;
                                            req_shift  <= SHIFT_L2;
                                            state      <= S_L2;
                                            phase      <= P_WAIT_BIAS;
                                        end else begin
                                            oc         <= oc + 4'd1;
                                            rom_b_addr <= {1'b0, oc} + 5'd1;
                                            phase      <= P_WAIT_BIAS;
                                        end
                                    end else begin
                                        py         <= py + 4'd1;
                                        rom_b_addr <= {1'b0, oc};
                                        phase      <= P_WAIT_BIAS;
                                    end
                                end else begin
                                    px         <= px + 4'd1;
                                    rom_b_addr <= {1'b0, oc};
                                    phase      <= P_WAIT_BIAS;
                                end
                            end else begin
                                best_pool  <= pool_next_best;
                                rom_b_addr <= {1'b0, oc};
                                ky         <= 2'd0;
                                kx         <= 2'd0;
                                if (dx == 1'b0) begin
                                    dx <= 1'b1;
                                end else begin
                                    dx <= 1'b0;
                                    dy <= 1'b1;
                                end
                                phase <= P_WAIT_BIAS;
                            end
                        end

                        default: phase <= P_WAIT_BIAS;
                    endcase
                end

                // ---------------------------------------------------------
                S_L2: begin
                    case (phase)
                        P_WAIT_BIAS: begin
                            mac_clear_bias <= 1'b1;
                            ram_l1_addr    <= l2_act_addr;
                            rom_w_addr     <= l2_w_addr;
                            kx             <= 2'd1;
                            ky             <= 2'd0;
                            ic             <= 2'd0;
                            phase          <= P_MAC_LOOP;
                        end

                        P_MAC_LOOP: begin
                            mac_acc_en  <= 1'b1;
                            ram_l1_addr <= l2_act_addr;
                            rom_w_addr  <= l2_w_addr;
                            if (kx == 2'd2) begin
                                kx <= 2'd0;
                                if (ky == 2'd2) begin
                                    ky <= 2'd0;
                                    if (ic == 2'd3) begin
                                        ic    <= 2'd0;
                                        phase <= P_MAC_PIPE1;
                                    end else begin
                                        ic <= ic + 2'd1;
                                    end
                                end else begin
                                    ky <= ky + 2'd1;
                                end
                            end else begin
                                kx <= kx + 2'd1;
                            end
                        end

                        P_MAC_PIPE1: begin
                            mac_acc_en <= 1'b1;
                            phase      <= P_MAC_PIPE2;
                        end

                        P_MAC_PIPE2: begin
                            mac_acc_en   <= 1'b0;
                            req_valid_in <= 1'b1;
                            phase        <= P_REQ_WAIT;
                        end

                        P_REQ_WAIT: begin
                            if (req_valid_out) begin
                                phase <= P_POOL_UPD;
                            end
                        end

                        P_POOL_UPD: begin
                            if (dy == 1'b1 && dx == 1'b1) begin
                                ram_l2_we   <= 1'b1;
                                ram_l2_addr <= l2_out_addr;
                                ram_l2_din  <= pool_next_best;
                                best_pool   <= 8'd0;
                                dy          <= 1'b0;
                                dx          <= 1'b0;
                                ic          <= 2'd0;
                                ky          <= 2'd0;
                                kx          <= 2'd0;

                                if (px == 4'd4) begin
                                    px <= 4'd0;
                                    if (py == 4'd4) begin
                                        py <= 4'd0;
                                        if (oc == 4'd7) begin
                                            // Transition to FC layer
                                            oc         <= 4'd0;
                                            fc_idx     <= 8'd0;
                                            act_sel    <= 2'd2;
                                            rom_b_addr <= 5'd12; // B_FC_BASE + 0
                                            state      <= S_FC;
                                            phase      <= P_WAIT_BIAS;
                                        end else begin
                                            oc         <= oc + 4'd1;
                                            rom_b_addr <= 5'd4 + {1'b0, oc} + 5'd1;
                                            phase      <= P_WAIT_BIAS;
                                        end
                                    end else begin
                                        py         <= py + 4'd1;
                                        rom_b_addr <= 5'd4 + {1'b0, oc};
                                        phase      <= P_WAIT_BIAS;
                                    end
                                end else begin
                                    px         <= px + 4'd1;
                                    rom_b_addr <= 5'd4 + {1'b0, oc};
                                    phase      <= P_WAIT_BIAS;
                                end
                            end else begin
                                best_pool  <= pool_next_best;
                                rom_b_addr <= 5'd4 + {1'b0, oc};
                                ic         <= 2'd0;
                                ky         <= 2'd0;
                                kx         <= 2'd0;
                                if (dx == 1'b0) begin
                                    dx <= 1'b1;
                                end else begin
                                    dx <= 1'b0;
                                    dy <= 1'b1;
                                end
                                phase <= P_WAIT_BIAS;
                            end
                        end

                        default: phase <= P_WAIT_BIAS;
                    endcase
                end

                // ---------------------------------------------------------
                S_FC: begin
                    case (phase)
                        P_WAIT_BIAS: begin
                            mac_clear_bias <= 1'b1;
                            ram_l2_addr    <= fc_idx; // 0
                            rom_w_addr     <= fc_w_addr;
                            fc_idx         <= 8'd1;
                            phase          <= P_MAC_LOOP;
                        end

                        P_MAC_LOOP: begin
                            mac_acc_en  <= 1'b1;
                            ram_l2_addr <= fc_idx;
                            rom_w_addr  <= fc_w_addr;
                            if (fc_idx == 8'd199) begin
                                fc_idx <= 8'd0;
                                phase  <= P_MAC_PIPE1;
                            end else begin
                                fc_idx <= fc_idx + 8'd1;
                            end
                        end

                        P_MAC_PIPE1: begin
                            mac_acc_en <= 1'b1;
                            phase      <= P_MAC_PIPE2;
                        end

                        P_MAC_PIPE2: begin
                            mac_acc_en <= 1'b0;
                            phase      <= P_FC_STORE;
                        end

                        P_FC_STORE: begin
                            logit[oc] <= mac_acc;
                            if (oc == 4'd9) begin
                                oc       <= 4'd0;
                                am_clear <= 1'b1;
                                am_cnt   <= 4'd0;
                                state    <= S_ARGMAX;
                                phase    <= P_WAIT_BIAS;
                            end else begin
                                oc         <= oc + 4'd1;
                                rom_b_addr <= 5'd12 + {1'b0, oc} + 5'd1;
                                fc_idx     <= 8'd0;
                                phase      <= P_WAIT_BIAS;
                            end
                        end

                        default: phase <= P_WAIT_BIAS;
                    endcase
                end

                // ---------------------------------------------------------
                S_ARGMAX: begin
                    if (am_cnt < 4'd10) begin
                        am_valid_in <= 1'b1;
                        am_idx_in   <= am_cnt;
                        am_logit_in <= logit[am_cnt];
                        am_cnt      <= am_cnt + 4'd1;
                    end else begin
                        // 1 cycle after last logit fed, am_best_idx holds result
                        state <= S_SEND;
                    end
                end

                // ---------------------------------------------------------
                S_SEND: begin
                    led_done  <= 1'b1;
                    led_class <= am_best_idx;
                    if (!uart_tx_busy) begin
                        uart_tx_start <= 1'b1;
                        uart_tx_data  <= {4'd0, am_best_idx};
                        state         <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
