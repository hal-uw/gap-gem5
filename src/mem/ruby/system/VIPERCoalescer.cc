/*
 * Copyright (c) 2013-2015 Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "mem/ruby/system/VIPERCoalescer.hh"

#include <algorithm>
#include <cassert>
#include <map>
#include <set>

#include "base/logging.hh"
#include "base/str.hh"
#include "cpu/testers/rubytest/RubyTester.hh"
#include "debug/GPUCoalescer.hh"
#include "debug/MemoryAccess.hh"
#include "debug/ProtocolTrace.hh"
#include "mem/packet.hh"
#include "mem/ruby/common/SubBlock.hh"
#include "mem/ruby/network/MessageBuffer.hh"
#include "mem/ruby/profiler/Profiler.hh"
#include "mem/ruby/slicc_interface/AbstractController.hh"
#include "mem/ruby/slicc_interface/RubyRequest.hh"
#include "mem/ruby/structures/CacheMemory.hh"
#include "mem/ruby/system/GPUCoalescer.hh"
#include "mem/ruby/system/RubySystem.hh"
#include "params/VIPERCoalescer.hh"

namespace gem5
{

namespace ruby
{

VIPERCoalescer::VIPERCoalescer(const Params &p)
    : GPUCoalescer(p),
      m_atomic_lane_grouping(p.atomic_lane_grouping),
      m_atomic_same_line_pipelining(p.atomic_same_line_pipelining),
      m_store_request_bytes(p.store_request_bytes),
      m_cache_inv_pkt(nullptr),
      m_num_pending_invs(0)
{
    fatal_if(m_store_request_bytes < 0 ||
             (m_store_request_bytes & (m_store_request_bytes - 1)),
             "store_request_bytes must be 0 or a power of two, not %d",
             m_store_request_bytes);
}

VIPERCoalescer::~VIPERCoalescer()
{
}

VIPERCoalescer::AtomicCoalescingResult
VIPERCoalescer::groupAtomicLanes(const AtomicLaneAddresses &addresses)
{
    AtomicCoalescingResult result;

    // Active lanes in quad visit order: p selects a quad within a quarter,
    // quarter a 16-lane quarter.
    std::vector<unsigned> visit_order;
    for (unsigned p = 0; p < 4; ++p) {
        for (unsigned quarter = 0; quarter < 4; ++quarter) {
            const unsigned quad = p + 4 * quarter;
            for (unsigned lane = 4 * quad; lane < 4 * quad + 4; ++lane) {
                if (addresses[lane]) {
                    visit_order.push_back(lane);
                }
            }
        }
    }

    // MI300X sends one request per 64-byte block when every active lane
    // uses a different word (e.g. unit stride: 4 requests for 64 lanes of
    // 4-byte words, 8 for 8-byte words), where the per-quad rule below
    // gives up to 16.
    std::vector<Addr> words;
    for (unsigned lane : visit_order) {
        words.push_back(*addresses[lane]);
    }
    std::sort(words.begin(), words.end());
    if (std::adjacent_find(words.begin(), words.end()) == words.end()) {
        std::map<Addr, size_t> index;   // block -> position in groups
        std::set<std::pair<unsigned, Addr>> lookups;   // (quad, block)
        for (unsigned lane : visit_order) {
            const Addr block = *addresses[lane] & ~Addr(63);
            lookups.insert({lane / 4, block});
            auto it = index.find(block);
            if (it == index.end()) {
                it = index.emplace(block, result.groups.size()).first;
                result.groups.push_back({block, lane / 4, {}});
            }
            result.groups[it->second].lanes.push_back(lane);
        }
        result.numLookups = lookups.size();
        return result;
    }

    // Model A: quarter-interleaved quads, one lookup per copy of the most
    // repeated word in each 64-byte block, joining only the previous
    // request.
    // p selects a quad within a quarter; quarter selects a 16-lane quarter.
    for (unsigned p = 0; p < 4; ++p) {
        for (unsigned quarter = 0; quarter < 4; ++quarter) {
            const unsigned quad = p + 4 * quarter;
            // Ordered maps give ascending block and word order.
            std::map<Addr, std::map<Addr, std::vector<unsigned>>> blocks;
            for (unsigned lane = 4 * quad; lane < 4 * quad + 4; ++lane) {
                if (addresses[lane]) {
                    const Addr addr = *addresses[lane];
                    assert(addr % 4 == 0);
                    blocks[addr & ~Addr(63)][addr].push_back(lane);
                }
            }

            for (const auto &[block, words] : blocks) {
                size_t copies = 0;
                for (const auto &[word, lanes] : words) {
                    copies = std::max(copies, lanes.size());
                }
                for (size_t k = 0; k < copies; ++k) {
                    std::vector<unsigned> lookup;
                    for (const auto &[word, lanes] : words) {
                        if (k < lanes.size()) {
                            lookup.push_back(lanes[k]);
                        }
                    }
                    ++result.numLookups;

                    bool join = false;
                    if (!result.groups.empty()) {
                        const auto &last = result.groups.back();
                        join = last.blockAddr == block &&
                               last.originQuad != quad;
                        for (unsigned lane : lookup) {
                            for (unsigned previous : last.lanes) {
                                if (addresses[lane] == addresses[previous]) {
                                    join = false;
                                }
                            }
                        }
                    }
                    if (join) {
                        auto &lanes = result.groups.back().lanes;
                        lanes.insert(lanes.end(), lookup.begin(),
                                     lookup.end());
                    } else {
                        result.groups.push_back({block, quad, lookup});
                    }
                }
            }
        }
    }

    return result;
}

void
VIPERCoalescer::coalescePackets(PerInstPackets &packets)
{
    if (packets.empty()) {
        return;
    }
    const bool special = m_usingRubyTester ||
        m_ruby_system->getWarmupEnabled() ||
        m_ruby_system->getCooldownEnabled();
    if (!special && m_store_request_bytes &&
        m_store_request_bytes < (int)m_ruby_system->getBlockSizeBytes() &&
        packets.front()->cmd == MemCmd::WriteReq) {
        coalesceStoreBlocks(packets);
        return;
    }
    if (!m_atomic_lane_grouping || !packets.front()->isAtomicOp() ||
        special) {
        GPUCoalescer::coalescePackets(packets);
        return;
    }

    const auto seq_num = packets.front()->req->getReqInstSeqNum();
    // Translation can deliver lanes in any order and across several cycles.
    // No packets from this instruction have been coalesced on this path yet.
    const int remaining = uncoalescedTable.getPacketsRemaining(seq_num);
    assert(remaining >= 0);
    fatal_if(packets.size() > static_cast<size_t>(remaining),
             "Too many packets for atomic instruction %d", seq_num);
    if (packets.size() != static_cast<size_t>(remaining)) {
        return;
    }

    AtomicLaneAddresses addresses{};
    std::array<PacketPtr, 64> lane_packets{};
    const auto size = packets.front()->getSize();
    const auto type = getRequestType(packets.front());
    for (auto pkt : packets) {
        auto *ruby_state = safe_cast<RubyPort::SenderState *>(
            pkt->senderState);
        auto *cu_state = safe_cast<ComputeUnit::DataPort::SenderState *>(
            ruby_state->predecessor);
        const auto lane = cu_state->port_index;
        fatal_if(lane < 0 || lane >= 64,
                 "Atomic packet has invalid lane %d", lane);
        fatal_if(lane_packets[lane], "Duplicate atomic lane %d", lane);
        fatal_if(!pkt->isAtomicOp() || getRequestType(pkt) != type ||
                 pkt->req->getReqInstSeqNum() != seq_num ||
                 (size != 4 && size != 8) || pkt->getSize() != size ||
                 pkt->getAddr() % size != 0,
                 "Atomic grouping requires aligned 4/8-byte lane packets");
        lane_packets[lane] = pkt;
        addresses[lane] = pkt->getAddr();
    }

    const auto grouping =
        groupAtomicLanes(addresses);
    const int num_groups = grouping.groups.size();
    fatal_if(num_groups > m_max_outstanding_requests,
             "Atomic instruction needs %d request slots, configured limit "
             "is %d", num_groups, m_max_outstanding_requests);
    if (num_groups > m_max_outstanding_requests - m_outstanding_count) {
        return;
    }

    DPRINTF(GPUCoalescer, "Atomic inst %d: %d lanes, %d lookups, "
            "%d requests\n", seq_num, packets.size(), grouping.numLookups,
            num_groups);
    for (unsigned id = 0; id < grouping.groups.size(); ++id) {
        const auto &group = grouping.groups[id];
        const Addr line = makeLineAddress(group.blockAddr);
        auto *request = new CoalescedRequest(seq_num, id);
        for (unsigned lane : group.lanes) {
            request->insertPacket(lane_packets[lane]);
        }
        request->setRubyType(type);
        request->setIssueTime(curCycle());
        // Queue it; issueReadyRequests (from completeIssue) decides whether
        // it can go out now.
        coalescedTable[line].push_back(request);
        coalescedReqs[seq_num].push_back(request);
        ++m_outstanding_count;
    }
    packets.clear();
}

void
VIPERCoalescer::coalesceStoreBlocks(PerInstPackets &packets)
{
    const auto seq_num = packets.front()->req->getReqInstSeqNum();
    // Wait until every lane's packet has arrived, then make one request per
    // store_request_bytes block written (a packet goes to the block of its
    // first byte), in ascending block order.
    const int remaining = uncoalescedTable.getPacketsRemaining(seq_num);
    assert(remaining >= 0);
    fatal_if(packets.size() > static_cast<size_t>(remaining),
             "Too many packets for store instruction %d", seq_num);
    if (packets.size() != static_cast<size_t>(remaining)) {
        return;
    }
    std::map<Addr, std::vector<PacketPtr>> blocks;
    for (auto pkt : packets) {
        fatal_if(pkt->cmd != MemCmd::WriteReq ||
                 pkt->req->getReqInstSeqNum() != seq_num,
                 "Store instruction %d mixes packet types", seq_num);
        blocks[pkt->getAddr() & ~Addr(m_store_request_bytes - 1)]
            .push_back(pkt);
    }
    const int num_requests = blocks.size();
    fatal_if(num_requests > m_max_outstanding_requests,
             "Store instruction needs %d request slots, configured limit "
             "is %d", num_requests, m_max_outstanding_requests);
    if (num_requests > m_max_outstanding_requests - m_outstanding_count) {
        return;
    }

    DPRINTF(GPUCoalescer, "Store inst %d: %d lanes, %d requests\n",
            seq_num, packets.size(), num_requests);
    const auto type = getRequestType(packets.front());
    unsigned id = 0;
    for (auto &[block, pkts] : blocks) {
        const Addr line = makeLineAddress(block);
        auto *request = new CoalescedRequest(seq_num, id++);
        for (auto pkt : pkts) {
            request->insertPacket(pkt);
        }
        request->setRubyType(type);
        request->setIssueTime(curCycle());
        coalescedTable[line].push_back(request);
        coalescedReqs[seq_num].push_back(request);
        ++m_outstanding_count;
        ++m_storeAcksPending[{seq_num, line}];

        // Count it as a pending write, as GPUCoalescer::coalescePacket does.
        auto *ss = safe_cast<RubyPort::SenderState *>(
            pkts.front()->senderState);
        pendingWriteInsts[seq_num].addPendingReq(
            ss->port, m_usingRubyTester ? nullptr : getDynInst(pkts.front()),
            m_usingRubyTester);
    }
    packets.clear();
}

void
VIPERCoalescer::issueReadyRequests(Addr address)
{
    const auto &queue = coalescedTable.at(address);
    const PacketPtr head = queue.front()->getFirstPkt();
    const bool atomic_head = m_atomic_lane_grouping && head->isAtomicOp();
    const bool store_head = m_store_request_bytes &&
        m_store_request_bytes < (int)m_ruby_system->getBlockSizeBytes() &&
        head->cmd == MemCmd::WriteReq;
    if (!atomic_head && !store_head) {
        GPUCoalescer::issueReadyRequests(address);
        return;
    }
    // Issue the instruction at the head of the line's queue with all its
    // requests for this line (atomic groups or store blocks); with same-line
    // atomic pipelining, also every later atomic instruction up to the first
    // load or store.
    auto it = queue.begin();
    for (bool first = true;
         it != queue.end() &&
         (first || (atomic_head && m_atomic_same_line_pipelining &&
                    (*it)->getFirstPkt()->isAtomicOp()));
         first = false) {
        const auto seq = (*it)->getSeqNum();
        for (; it != queue.end() && (*it)->getSeqNum() == seq; ++it) {
            if (!(*it)->isIssued()) {
                (*it)->markIssued();
                issueRequest(*it);
            }
        }
    }
}

// Places an uncoalesced packet in uncoalescedTable. If the packet is a
// special type (MemFence, scoping, etc), it is issued immediately.
RequestStatus
VIPERCoalescer::makeRequest(PacketPtr pkt)
{
    // VIPER only supports following memory request types
    //    MemSyncReq & INV_L1 : TCP cache invalidation
    //    ReadReq             : cache read
    //    WriteReq            : cache write
    //    AtomicOp            : cache atomic
    //    Flush               : flush and invalidate cache
    //
    // VIPER does not expect MemSyncReq & Release since compute unit
    // does not specify an equivalent type of memory request.
    assert((pkt->cmd == MemCmd::MemSyncReq && pkt->req->isInvL1()) ||
           (pkt->cmd == MemCmd::MemSyncReq && pkt->req->isInvL2()) ||
            pkt->cmd == MemCmd::ReadReq ||
            pkt->cmd == MemCmd::WriteReq ||
            pkt->cmd == MemCmd::FlushReq ||
            pkt->isAtomicOp());

    if (pkt->req->isInvL1() && m_cache_inv_pkt) {
        // In VIPER protocol, the coalescer is not able to handle two or
        // more cache invalidation requests at a time. Cache invalidation
        // requests must be serialized to ensure that all stale data in
        // TCP are invalidated correctly. If there's already a pending
        // cache invalidation request, we must retry this request later
        return RequestStatus_Aliased;
    }

    GPUCoalescer::makeRequest(pkt);

    if (pkt->req->isInvL1()) {
        // In VIPER protocol, a compute unit sends a MemSyncReq with INV_L1
        // flag to invalidate TCP. Upon receiving a request of this type,
        // VIPERCoalescer starts a cache walk to invalidate all valid entries
        // in TCP. The request is completed once all entries are invalidated.
        assert(!m_cache_inv_pkt);
        m_cache_inv_pkt = pkt;
        invTCP();
    }

    if (pkt->req->isInvL2()) {
        invTCC(pkt);
    }

    return RequestStatus_Issued;
}

void
VIPERCoalescer::issueRequest(CoalescedRequest* crequest)
{
    PacketPtr pkt = crequest->getFirstPkt();

    int proc_id = -1;
    if (pkt != NULL && pkt->req->hasContextId()) {
        proc_id = pkt->req->contextId();
    }

    // If valid, copy the pc to the ruby request
    Addr pc = 0;
    if (pkt->req->hasPC()) {
        pc = pkt->req->getPC();
    }

    Addr line_addr = makeLineAddress(pkt->getAddr());

    // Creating WriteMask that records written bytes
    // and atomic operations. This enables partial writes
    // and partial reads of those writes
    uint32_t blockSize = m_ruby_system->getBlockSizeBytes();
    DataBlock dataBlock(blockSize);
    dataBlock.clear();
    std::vector<bool> accessMask(blockSize,false);
    std::vector< std::pair<int,AtomicOpFunctor*> > atomicOps;
    uint32_t tableSize = crequest->getPackets().size();
    for (int i = 0; i < tableSize; i++) {
        PacketPtr tmpPkt = crequest->getPackets()[i];
        uint32_t tmpOffset = (tmpPkt->getAddr()) - line_addr;
        uint32_t tmpSize = tmpPkt->getSize();
        if (tmpPkt->isAtomicOp()) {
            std::pair<int,AtomicOpFunctor *> tmpAtomicOp(tmpOffset,
                                                        tmpPkt->getAtomicOp());
            atomicOps.push_back(tmpAtomicOp);
        } else if (tmpPkt->isWrite()) {
            dataBlock.setData(tmpPkt->getPtr<uint8_t>(),
                              tmpOffset, tmpSize);
        }
        for (int j = 0; j < tmpSize; j++) {
            accessMask[tmpOffset + j] = true;
        }
    }
    std::shared_ptr<RubyRequest> msg;
    if (pkt->isAtomicOp()) {
        msg = std::make_shared<RubyRequest>(clockEdge(), blockSize,
                              m_ruby_system, pkt->getAddr(), pkt->getSize(),
                              pc, crequest->getRubyType(),
                              RubyAccessMode_Supervisor, pkt,
                              PrefetchBit_No, proc_id, 100,
                              blockSize, accessMask,
                              dataBlock, atomicOps, crequest->getSeqNum());
        msg->m_atomicGroupId = crequest->getGroupId();
    } else {
        msg = std::make_shared<RubyRequest>(clockEdge(), blockSize,
                              m_ruby_system, pkt->getAddr(), pkt->getSize(),
                              pc, crequest->getRubyType(),
                              RubyAccessMode_Supervisor, pkt,
                              PrefetchBit_No, proc_id, 100,
                              blockSize, accessMask,
                              dataBlock, crequest->getSeqNum());
    }

    if (pkt->cmd == MemCmd::WriteReq) {
        makeWriteCompletePkts(crequest);
    }

    DPRINTFR(ProtocolTrace, "%15s %3s %10s%20s %6s>%-6s %s %s\n",
             curTick(), m_version, "Coal", "Begin", "", "",
             printAddress(msg->getPhysicalAddress()),
             RubyRequestType_to_string(crequest->getRubyType()));

    fatal_if(crequest->getRubyType() == RubyRequestType_IFETCH,
             "there should not be any I-Fetch requests in the GPU Coalescer");

    if (!deadlockCheckEvent.scheduled()) {
        schedule(deadlockCheckEvent,
                 m_deadlock_threshold * clockPeriod() +
                 curTick());
    }

    assert(m_mandatory_q_ptr);
    Tick latency = cyclesToTicks(
        m_controller->mandatoryQueueLatency(crequest->getRubyType()));
    m_mandatory_q_ptr->enqueue(msg, clockEdge(), latency,
                               m_ruby_system->getRandomization(),
                               m_ruby_system->getWarmupEnabled());
}

void
VIPERCoalescer::makeWriteCompletePkts(CoalescedRequest* crequest)
{
    // In VIPER protocol, for each write request, down-stream caches
    // return two responses: writeCallback and writeCompleteCallback.
    // We need to prepare a writeCompletePkt for each write request so
    // that when writeCompleteCallback is called, we can respond
    // requesting wavefront right away.
    // writeCompletePkt inherits request and senderState of the original
    // write request packet so that we can find the original requestor
    // later. This assumes that request and senderState are not deleted
    // before writeCompleteCallback is called.

    auto key = crequest->getSeqNum();
    std::vector<PacketPtr>& req_pkts = crequest->getPackets();

    for (auto pkt : req_pkts) {
        DPRINTF(GPUCoalescer, "makeWriteCompletePkts: instSeqNum %d\n",
                key);
        assert(pkt->cmd == MemCmd::WriteReq);

        PacketPtr writeCompletePkt = new Packet(pkt->req,
            MemCmd::WriteCompleteResp);
        writeCompletePkt->setAddr(pkt->getAddr());
        writeCompletePkt->senderState = pkt->senderState;
        m_writeCompletePktMap[key].push_back(writeCompletePkt);
    }
}

void
VIPERCoalescer::writeCompleteCallback(Addr addr, uint64_t instSeqNum)
{
    DPRINTF(GPUCoalescer, "writeCompleteCallback: instSeqNum %d addr 0x%x\n",
            instSeqNum, addr);

    // A split store sent several write-throughs for this line; answer the
    // line's packets only when the last one is acknowledged.
    auto acks = m_storeAcksPending.find({instSeqNum, addr});
    if (acks != m_storeAcksPending.end()) {
        if (--acks->second > 0) {
            return;
        }
        m_storeAcksPending.erase(acks);
    }

    auto key = instSeqNum;
    assert(m_writeCompletePktMap.count(key) == 1 &&
           !m_writeCompletePktMap[key].empty());

    m_writeCompletePktMap[key].erase(
        std::remove_if(
            m_writeCompletePktMap[key].begin(),
            m_writeCompletePktMap[key].end(),
            [this,addr](PacketPtr writeCompletePkt) -> bool {
                if (makeLineAddress(writeCompletePkt->getAddr()) == addr) {
                    RubyPort::SenderState *ss =
                        safe_cast<RubyPort::SenderState *>
                            (writeCompletePkt->senderState);
                    MemResponsePort *port = ss->port;
                    assert(port != NULL);

                    writeCompletePkt->senderState = ss->predecessor;
                    delete ss;
                    port->hitCallback(writeCompletePkt);
                    return true;
                }
                return false;
            }
        ),
        m_writeCompletePktMap[key].end()
    );

    trySendRetries();

    if (m_writeCompletePktMap[key].empty())
        m_writeCompletePktMap.erase(key);
}

void
VIPERCoalescer::invTCPCallback(Addr addr)
{
    assert(m_cache_inv_pkt && m_num_pending_invs > 0);

    m_num_pending_invs--;

    if (m_num_pending_invs == 0) {
        std::vector<PacketPtr> pkt_list { m_cache_inv_pkt };
        m_cache_inv_pkt = nullptr;
        completeHitCallback(pkt_list);
    }
}

/**
  * Invalidate TCP
  */
void
VIPERCoalescer::invTCP()
{
    int size = m_dataCache_ptr->getNumBlocks();
    DPRINTF(GPUCoalescer,
            "There are %d Invalidations outstanding before Cache Walk\n",
            m_num_pending_invs);
    // Walk the cache
    for (int i = 0; i < size; i++) {
        Addr addr = m_dataCache_ptr->getAddressAtIdx(i);
        // Evict Read-only data
        RubyRequestType request_type = RubyRequestType_REPLACEMENT;
        std::shared_ptr<RubyRequest> msg = std::make_shared<RubyRequest>(
            clockEdge(), m_ruby_system->getBlockSizeBytes(), m_ruby_system,
            addr, 0, 0, request_type, RubyAccessMode_Supervisor, nullptr);
        DPRINTF(GPUCoalescer, "Evicting addr 0x%x\n", addr);
        assert(m_mandatory_q_ptr != NULL);
        Tick latency = cyclesToTicks(
            m_controller->mandatoryQueueLatency(request_type));
        m_mandatory_q_ptr->enqueue(msg, clockEdge(), latency,
                                   m_ruby_system->getRandomization(),
                                   m_ruby_system->getWarmupEnabled());
        m_num_pending_invs++;
    }
    DPRINTF(GPUCoalescer,
            "There are %d Invalidatons outstanding after Cache Walk\n",
            m_num_pending_invs);
}

void
VIPERCoalescer::invTCCCallback(Addr addr)
{
    for (auto& pkt : m_pending_invl2s[addr]) {
        RubyPort::SenderState *ss =
            safe_cast<RubyPort::SenderState *>(pkt->senderState);
        MemResponsePort *port = ss->port;
        assert(port != nullptr);

        // Now convert to MemSyncResp
        pkt->makeResponse();

        pkt->senderState = ss->predecessor;
        delete ss;
        port->hitCallback(pkt);
    }
    m_pending_invl2s.erase(addr);
}

/*
 * Send an invalidate to a specific address in the TCC.
 */
void
VIPERCoalescer::invTCC(PacketPtr pkt)
{
    assert(pkt);
    assert(pkt->req);

    Addr addr = pkt->req->getPaddr();
    RubyRequestType request_type = RubyRequestType_InvL2;

    std::shared_ptr<RubyRequest> msg = std::make_shared<RubyRequest>(
        clockEdge(), m_ruby_system->getBlockSizeBytes(), m_ruby_system,
        addr, 0, 0, request_type, RubyAccessMode_Supervisor, nullptr);

    DPRINTF(GPUCoalescer, "Sending L2 invalidate to 0x%x\n", addr);

    assert(m_mandatory_q_ptr);
    Tick latency = cyclesToTicks(
        m_controller->mandatoryQueueLatency(request_type));
    m_mandatory_q_ptr->enqueue(msg, clockEdge(), latency,
                               m_ruby_system->getRandomization(),
                               m_ruby_system->getWarmupEnabled());

    m_pending_invl2s[addr].push_back(pkt);
}

} // namespace ruby
} // namespace gem5
