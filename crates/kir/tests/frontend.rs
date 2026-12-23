use kir::{
    ir::Module,
    ptx::{lower, text_entries},
};

#[test]
fn module_checks_and_entry_diagnostics_survive_single_pass_verification() {
    let bad = lower(".entry k(){ret;} .entry k(){ret;}").expect_err("duplicate name");
    assert_eq!(bad.entry, "PTX module");
    assert!(bad.reason.to_string().contains("duplicate kernel"));
    let bad = lower(".entry k(){ret;} .entry bad(){mov.u32 %missing,1;}").expect_err("bad operand");
    assert_eq!(bad.entry, "bad");
    assert_eq!(bad.opcode.as_deref(), Some("mov.u32"));
    assert!(lower(".entry k(){.reg .b32 %r<3>; .reg .b32 %r1; ret;}").is_err());
}

#[test]
fn nested_names_and_grouped_operands_keep_their_token_boundaries() {
    let input = r#"
.file 1 "a,b"
.entry k() {
    .reg .b64 %ptr;
    .reg .b32 %r<2>;
    { .reg .b32 %r0;
      ld.shared::cta.v2.b32 {%r0,%r1}, [%ptr-4]; /* comment */
    }
    mov.b32 %r0,/* inline */%r1; // outer name
    ret;
}"#;
    let entry = text_entries(input).expect("lex")[0].parse().expect("parse");
    let kir::ptx::Item::Inst(pair) = &entry.body[0] else {
        panic!("expected load")
    };
    assert_eq!(pair.opcode, "ld.shared::cta.v2.b32");
    assert_eq!(pair.operands, ["{%r0:kir1,%r1}", "[%ptr-4]"]);
    let kir::ptx::Item::Inst(mov) = &entry.body[1] else {
        panic!("expected move")
    };
    assert_eq!(mov.operands, ["%r0", "%r1"]);
    assert!(text_entries(".entry k(){/*").is_err());
}

#[test]
fn verifier_handles_dense_and_sparse_definitions_without_id_sized_allocations() {
    let input = "kir 1\nkernel k 0 0 0\nblock ^0\n %4294967295:i32 = const 0x1\n %0:i32 = alu add false false rne false false %4294967295 %4294967295\n ret\nend\n";
    input.parse::<Module>().expect("valid high IDs");
    for id in ["0", "4294967295"] {
        let duplicate = input.replace(" ret", &format!(" %{id}:i32 = const 0x2\n ret"));
        assert!(
            duplicate
                .parse::<Module>()
                .expect_err("duplicate")
                .to_string()
                .contains("duplicate definition")
        );
    }
    let missing = input.replace("%4294967295 %4294967295", "%1 %4294967295");
    assert!(
        missing
            .parse::<Module>()
            .expect_err("undefined")
            .to_string()
            .contains("undefined value")
    );
}
