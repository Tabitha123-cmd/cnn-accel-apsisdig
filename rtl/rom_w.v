// Weight and bias synchronous ROM
// FPGA / Sim: $readmemh into M10K/block memory
// ASIC (`ifdef ASIC): case-statement ROM from export/weights_rom.v
`default_nettype none

module rom_w #(
    parameter W_CONV1_FILE = "export/w_conv1.mem",
    parameter W_CONV2_FILE = "export/w_conv2.mem",
    parameter W_FC_FILE    = "export/w_fc.mem",
    parameter B_ALL_FILE   = "export/b_all.mem"
) (
    input  wire               clk,
    input  wire        [11:0] w_addr,
    output wire signed [7:0]  w_data,
    input  wire        [4:0]  b_addr,
    output wire signed [31:0] b_data
);

`ifdef ASIC
    weights_rom u_weights_rom (
        .clk    (clk),
        .w_addr (w_addr),
        .w_data (w_data),
        .b_addr (b_addr),
        .b_data (b_data)
    );
`else
    (* ramstyle = "M10K" *) reg signed [7:0]  rom_c1 [0:35];
    (* ramstyle = "M10K" *) reg signed [7:0]  rom_c2 [0:287];
    (* ramstyle = "M10K" *) reg signed [7:0]  rom_fc [0:1999];
    reg signed [31:0] rom_b  [0:21];

    reg signed [7:0]  w_data_r;
    reg signed [31:0] b_data_r;

    initial begin
        $readmemh(W_CONV1_FILE, rom_c1);
        $readmemh(W_CONV2_FILE, rom_c2);
        $readmemh(W_FC_FILE,    rom_fc);
        $readmemh(B_ALL_FILE,   rom_b);
    end

    always @(posedge clk) begin
        if (w_addr < 12'd36) begin
            w_data_r <= rom_c1[w_addr[5:0]];
        end else if (w_addr < 12'd324) begin
            w_data_r <= rom_c2[w_addr - 12'd36];
        end else if (w_addr < 12'd2324) begin
            w_data_r <= rom_fc[w_addr - 12'd324];
        end else begin
            w_data_r <= 8'sd0;
        end

        if (b_addr < 5'd22) begin
            b_data_r <= rom_b[b_addr];
        end else begin
            b_data_r <= 32'sd0;
        end
    end

    assign w_data = w_data_r;
    assign b_data = b_data_r;
`endif

endmodule

`default_nettype wire
