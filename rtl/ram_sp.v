// Single-port synchronous-read RAM (no array reset -> M10K on Cyclone V, FF on ASIC)
`default_nettype none

module ram_sp #(
    parameter integer ADDR_W = 10,
    parameter integer DEPTH  = 784
) (
    input  wire              clk,
    input  wire              we,
    input  wire [ADDR_W-1:0] addr,
    input  wire [7:0]        din,
    output reg  [7:0]        dout
);
    (* ramstyle = "M10K" *) reg [7:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we) begin
            mem[addr] <= din;
        end
        dout <= mem[addr];
    end
endmodule

`default_nettype wire
