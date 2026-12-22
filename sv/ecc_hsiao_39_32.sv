// Hsiao SECDED(39,32) encoder/decoder: synthesizable, combinational.
//
// Uses the SAME H matrix as mcu/ecc.py -- H_COL is generated into
// h_matrix.svh by scripts/gen_h_matrix_sv.py from the Python construction,
// so the two implementations cannot diverge. See mcu/ecc.py for the
// construction and the SEC-DED argument (odd-weight, all-distinct columns).
//
// No classes, no UVM, no user-defined nettypes. Plain combinational logic
// only (always_comb, for loops over bit positions) so this synthesizes with
// a generic cell library (see sv/Makefile's `synth` target).

module ecc_hsiao_39_32 (
    input  logic [31:0] data_in,      // encoder input (32 data bits)
    output logic [38:0] codeword_out, // encoder output (32 data + 7 check)

    input  logic [38:0] codeword_in,       // decoder input (received word)
    output logic [31:0] data_out,          // decoder's best-effort corrected data
    output logic        single_err_corrected,
    output logic        double_err_detected // syndrome nonzero, no matching column
);

`include "h_matrix.svh"

    // ---------------- Encoder ----------------
    // check[k] = XOR over data bits j where h_col(j)[k] == 1
    always_comb begin
        logic [N_CHECK-1:0] check;
        check = '0;
        for (int j = 0; j < N_DATA; j++) begin
            if (data_in[j]) check = check ^ h_col(j);
        end
        codeword_out = {check, data_in};
    end

    // ---------------- Decoder ----------------
    logic [N_CHECK-1:0] syndrome;
    logic [31:0]        corrected;
    logic                match_found;
    logic [5:0]          match_col; // 0..38 fits in 6 bits

    always_comb begin
        syndrome = '0;
        for (int i = 0; i < N_TOTAL; i++) begin
            if (codeword_in[i]) syndrome = syndrome ^ h_col(i);
        end

        match_found = 1'b0;
        match_col   = '0;
        if (syndrome != '0) begin
            for (int j = 0; j < N_TOTAL; j++) begin
                if (h_col(j) == syndrome) begin
                    match_found = 1'b1;
                    match_col   = j[5:0];
                end
            end
        end

        corrected = codeword_in[31:0];
        if (match_found && match_col < N_DATA) begin
            corrected[match_col] = ~corrected[match_col];
        end
        // A matched check-bit column (match_col >= N_DATA) means a check bit
        // itself was wrong: data is already correct, nothing to flip there.

        data_out             = corrected;
        single_err_corrected = (syndrome != '0) && match_found;
        double_err_detected  = (syndrome != '0) && !match_found;
    end

endmodule
