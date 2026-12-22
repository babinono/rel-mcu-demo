// rnm_cell: a BEHAVIORAL, real-number ("RNM") model of a 6T SRAM cell's two
// storage nodes, for single-event-upset demonstration. This is NOT a
// transistor-level or SPICE-accurate model and is NOT synthesizable (it uses
// `real` nets, #-delays and a free-running settle loop -- see sv/Makefile's
// `synth` target, which only synthesizes ecc_hsiao_39_32 and scrubber).
//
// Every numeric default below is ILLUSTRATIVE, NOT CALIBRATED against any
// measured process or device: same posture as the rest of this repo's
// physics model (see mcu/attention.py, config.yaml).
//
// Model:
//  - Two real nodes q, qb, each with lumped capacitance C_NODE_FF.
//  - A cross-coupled restoring current pulls each node toward the rail set
//    by the OTHER node (q's target is VDD if qb is low, else 0; symmetric
//    for qb), linear near the target and saturating at I_SAT -- a crude,
//    deliberately simple stand-in for what cross-coupled inverters do, not
//    a transistor I-V model.
//  - An injected double-exponential current
//        I(t) = Q/(tf-tr) * (exp(-t/tf) - exp(-t/tr))
//    is applied to whichever node is the SENSITIVE one at the moment of
//    injection: the node currently holding logic 1 (its reverse-biased
//    drain is what a real ionizing strike discharges). The other node only
//    responds via the restoring coupling, not directly.
//  - Both nodes are clamped to [-0.3, VDD+0.3] V, a crude stand-in for
//    bias-dependent clamping (diode conduction etc.), not a device model.
//
// Each instance owns its own state; no `real` state is shared across
// instances (only `parameter real` values, which are read-only per the
// brief).
`timescale 1ps/1fs

module rnm_cell #(
    parameter real C_NODE_FF    = 1.0,   // node capacitance, fF, illustrative
    parameter real VDD          = 1.8,   // V, illustrative
    parameter real GM           = 0.10,  // restoring transconductance, fC/(ps*V) == mA/V, illustrative
    parameter real I_SAT        = 0.05,  // restoring current saturation, fC/ps == mA, illustrative
    parameter real TR_PS        = 5.0,   // double-exp rise time constant, ps
    parameter real TF_PS        = 150.0, // double-exp fall time constant, ps
    parameter real SETTLE_PS    = 3000.0,// integration window after an injection (~20x TF_PS)
    parameter real WRITE_SETTLE_PS = 100.0 // shorter window after a plain write (no pulse to decay)
) (
    input  logic clk,
    input  logic rst_n,
    input  logic we,          // synchronous write enable (sampled on posedge clk)
    input  logic wdata,
    input  logic inj_trig,    // asynchronous one-cycle pulse: start a charge injection
    input  real  inj_charge_fC,
    output logic bit_out,
    output logic upset,       // sticky until the next write
    output real  q,
    output real  qb
);

    // NOTE on timing: `we`/`wdata` are sampled synchronously on posedge clk
    // (array-level writes are word-at-a-time and synchronous); the node
    // dynamics themselves free-run at a 1ps step, independent of clk, via
    // the `kick` event below -- that's the "fixed 1ps step only while a
    // pulse is active or not settled, event-driven otherwise" from the
    // brief: outside an active settle window this process is blocked on
    // `@(kick)`, not ticking.
    //
    // LIMITATION: a `we` or `inj_trig` that arrives while a previous kick's
    // settle loop is still running is missed (the `always @(kick)` body
    // must return to its `@(kick)` wait before it can fire again). Callers
    // (sram_array_rnm.sv, tb_macro.sv) must space operations on the same
    // cell by more than SETTLE_PS; this is documented, not silently
    // tolerated.

    logic stored_data;
    event  kick;
    real   pulse_charge_fC;

    initial begin
        q = 0.0; qb = VDD; stored_data = 1'b0; upset = 1'b0;
    end

    assign bit_out = (q > VDD / 2.0);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q <= 0.0; qb <= VDD; stored_data <= 1'b0; upset <= 1'b0;
        end else if (we) begin
            q <= wdata ? VDD : 0.0;
            qb <= wdata ? 0.0 : VDD;
            stored_data <= wdata;
            upset <= 1'b0;
            pulse_charge_fC <= 0.0;
            -> kick;
        end
    end

    always @(posedge inj_trig) begin
        pulse_charge_fC <= inj_charge_fC;
        -> kick;
    end

    // Real-number node integration: event-driven idle, fixed 1ps step while
    // active. See file header for the restoring/injection current model.
    always @(kick) begin
        real window_ps;
        real t0_ps;
        real target_q, target_qb;
        real i_rest_q, i_rest_qb;
        real t_since_ps, i_inj;
        logic sensitive_is_q;

        window_ps   = (pulse_charge_fC > 0.0) ? SETTLE_PS : WRITE_SETTLE_PS;
        t0_ps       = $realtime;
        sensitive_is_q = (q > VDD / 2.0); // node holding logic 1 at trigger time

        while (($realtime - t0_ps) < window_ps) begin
            #1;

            target_q  = (qb < VDD / 2.0) ? VDD : 0.0;
            target_qb = (q  < VDD / 2.0) ? VDD : 0.0;

            i_rest_q  = GM * (target_q  - q);
            if (i_rest_q  >  I_SAT) i_rest_q  =  I_SAT;
            if (i_rest_q  < -I_SAT) i_rest_q  = -I_SAT;
            i_rest_qb = GM * (target_qb - qb);
            if (i_rest_qb >  I_SAT) i_rest_qb =  I_SAT;
            if (i_rest_qb < -I_SAT) i_rest_qb = -I_SAT;

            i_inj = 0.0;
            if (pulse_charge_fC > 0.0) begin
                t_since_ps = $realtime - t0_ps;
                i_inj = (pulse_charge_fC / (TF_PS - TR_PS))
                        * ($exp(-t_since_ps / TF_PS) - $exp(-t_since_ps / TR_PS));
                if (i_inj < 0.0) i_inj = 0.0; // guards tiny negative rounding near t=0
            end

            q  = q  + 1.0 * (i_rest_q  - (sensitive_is_q  ? i_inj : 0.0)) / C_NODE_FF;
            qb = qb + 1.0 * (i_rest_qb - (sensitive_is_q ? 0.0 : i_inj)) / C_NODE_FF;

            if (q  < -0.3) q  = -0.3;
            if (q  >  VDD + 0.3) q  = VDD + 0.3;
            if (qb < -0.3) qb = -0.3;
            if (qb >  VDD + 0.3) qb = VDD + 0.3;
        end

        upset = (bit_out != stored_data);
    end

endmodule
