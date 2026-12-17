# ModelSim - Intel FPGA Starter Edition automated regression script
# Run from project root (D:/cnn-accel):
#   vsim -c -do sim/run_sim.do

file mkdir sim/work
file mkdir sim/logs

vlib sim/work
vmap work sim/work

vlog -work sim/work +incdir+export rtl/*.v tb/*.v

foreach tb {tb_mac tb_requant tb_argmax tb_uart tb_layer1 tb_layer2 tb_core tb_top} {
    vsim -onfinish stop -l sim/logs/${tb}.log -work sim/work ${tb}
    run -all
    quit -sim
}

#quit -f
